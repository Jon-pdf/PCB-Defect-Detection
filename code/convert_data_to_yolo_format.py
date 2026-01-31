import os
import random
import shutil
import xml.etree.ElementTree as ET

data_path = "./data/PCB_DATASET"

def convert_to_yolo_format(data_path, output_dir_name="yolo", split=(0.8, 0.1, 0.1), seed=13):
    """
    Convert a dataset that has:
      data_path/Annotations/<defect_type>/*.xml    (PASCAL VOC XMLs)
      data_path/images/<defect_type>/*.(jpg|png|jpeg)
    into YOLO format with train/val/test splits (images + labels).
    Creates output at data_path/<output_dir_name>/{train,val,test}/{images,labels}
    Also writes a classes.txt file with one class name per line.
    """
    random.seed(seed)

    # find annotations and images root (case-insensitive common names)
    possible_ann = ["Annotations", "annotations"]
    possible_imgs = ["images", "Images", "JPEGImages", "jpg_images"]
    ann_root = None
    imgs_root = None
    for name in possible_ann:
        p = os.path.join(data_path, name)
        if os.path.isdir(p):
            ann_root = p
            break
    for name in possible_imgs:
        p = os.path.join(data_path, name)
        if os.path.isdir(p):
            imgs_root = p
            break
    if ann_root is None:
        raise FileNotFoundError("Annotations folder not found under data_path")
    if imgs_root is None:
        raise FileNotFoundError("Images folder not found under data_path")

    # gather all xml files
    xml_files = []
    for root, _, files in os.walk(ann_root):
        for f in files:
            if f.lower().endswith(".xml"):
                xml_files.append(os.path.join(root, f))
    if not xml_files:
        raise FileNotFoundError("No XML annotation files found under Annotations")

    # helper: find matching image for a given xml basename by searching imgs_root
    img_extensions = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"]
    def find_image_for_basename(basename):
        for root, _, files in os.walk(imgs_root):
            for f in files:
                name, ext = os.path.splitext(f)
                if name == basename and ext.lower() in img_extensions:
                    return os.path.join(root, f)
        return None

    dataset_items = []  # list of tuples (image_path, list_of_objects) where object=(class_name, xmin,ymin,xmax,ymax)
    classes_set = set()

    for xml_path in xml_files:
        try:
            tree = ET.parse(xml_path)
            root = tree.getroot()
        except Exception as e:
            print(f"Warning: failed parsing {xml_path}: {e}")
            continue

        filename_node = root.find("filename")
        if filename_node is None or not filename_node.text:
            # try path/annotation filename fallback from xml file name
            basename = os.path.splitext(os.path.basename(xml_path))[0]
        else:
            basename = os.path.splitext(filename_node.text.strip())[0]

        img_path = find_image_for_basename(basename)
        if img_path is None:
            print(f"Warning: image for {basename} not found (XML: {xml_path}), skipping")
            continue

        size_node = root.find("size")
        if size_node is None:
            print(f"Warning: no size info in {xml_path}, skipping")
            continue
        width = int(size_node.findtext("width", "0"))
        height = int(size_node.findtext("height", "0"))
        if width == 0 or height == 0:
            print(f"Warning: invalid image size in {xml_path}, skipping")
            continue

        objects = []
        for obj in root.findall("object"):
            name_node = obj.find("name")
            bnd = obj.find("bndbox")
            if name_node is None or bnd is None:
                print("No name or bndbox in object, skipping")
                continue
            cls_name = name_node.text.strip()
            try:
                xmin = int(float(bnd.findtext("xmin", "0")))
                ymin = int(float(bnd.findtext("ymin", "0")))
                xmax = int(float(bnd.findtext("xmax", "0")))
                ymax = int(float(bnd.findtext("ymax", "0")))
            except Exception:
                print(f"Warning: invalid bounding box in {xml_path}, skipping object")
                continue
            # clip coordinates to image bounds
            xmin = max(0, min(xmin, width - 1))
            ymin = max(0, min(ymin, height - 1))
            xmax = max(0, min(xmax, width - 1))
            ymax = max(0, min(ymax, height - 1))
            if xmax <= xmin or ymax <= ymin:
                print(f"Warning: zero-area bounding box in {xml_path}, skipping object")
                continue
            objects.append((cls_name, xmin, ymin, xmax, ymax))
            classes_set.add(cls_name)

        if not objects:
            print(f"Warning: no valid objects found in {xml_path}, skipping image")
            # YOLO typically expects labels even if empty; here skip images with no valid objects
            continue

        dataset_items.append((img_path, width, height, objects))

    if not dataset_items:
        raise RuntimeError("No valid dataset items found after parsing annotations")

    # create class list (stable ordering)
    classes = sorted(classes_set)
    class_to_idx = {c: i for i, c in enumerate(classes)}

    # prepare output directories
    out_root = os.path.join(data_path, output_dir_name)
    for split_name in ("train", "val", "test"):
        for sub in ("images", "labels"):
            os.makedirs(os.path.join(out_root, split_name, sub), exist_ok=True)

    # write data.yaml (Ultralytics YOLO format)
    data_yaml = os.path.join(out_root, "data.yaml")
    with open(data_yaml, "w", encoding="utf-8") as f:
        f.write("# data.yaml\n\n")
        f.write("# 1. ROOT PATH (where the train/ val/ and test/ folders are located)\n")
        f.write(f"path: '{out_root}'\n\n")
        f.write("# 2. RELATIVE PATHS (the YOLO script will look for 'train/images' and 'train/labels')\n")
        f.write("train: 'train'\n")
        f.write("val: 'val'\n")
        f.write("test: 'test'\n\n")
        f.write("# 3. CLASS INFORMATION\n")
        f.write(f"nc: {len(classes)}\n")
        f.write("names:\n")
        for i, c in enumerate(classes):
            f.write(f"  {i}: '{c}'\n")

    # shuffle and split
    random.shuffle(dataset_items)
    n = len(dataset_items)
    n_train = int(n * split[0])
    n_val = int(n * split[1])
    # ensure at least one item in val/test if possible
    if n_train == n:
        n_train = max(0, n - 2)
    n_test = n - n_train - n_val
    if n_test == 0 and n - n_train > 1:
        n_test = 1
        n_val = max(0, n - n_train - n_test)

    train_items = dataset_items[:n_train]
    val_items = dataset_items[n_train:n_train + n_val]
    test_items = dataset_items[n_train + n_val:]

    def write_split(items, split_name):
        for img_path, width, height, objects in items:
            base = os.path.splitext(os.path.basename(img_path))[0]
            dest_img = os.path.join(out_root, split_name, "images", os.path.basename(img_path))
            dest_lbl = os.path.join(out_root, split_name, "labels", base + ".txt")

            # copy image
            try:
                shutil.copy2(img_path, dest_img)
            except Exception as e:
                print(f"Warning: failed copying image {img_path} -> {dest_img}: {e}")
                continue

            # write label file in YOLO format
            lines = []
            for (cls_name, xmin, ymin, xmax, ymax) in objects:
                cls_idx = class_to_idx[cls_name]
                x_center = (xmin + xmax) / 2.0 / width
                y_center = (ymin + ymax) / 2.0 / height
                w = (xmax - xmin) / width
                h = (ymax - ymin) / height
                lines.append(f"{cls_idx} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}")
            with open(dest_lbl, "w", encoding="utf-8") as f:
                f.write("\n".join(lines))

    write_split(train_items, "train")
    write_split(val_items, "val")
    write_split(test_items, "test")

    print(f"Done. Exported {len(train_items)} train, {len(val_items)} val, {len(test_items)} test items to {out_root}")
    print(f"Data YAML saved to {data_yaml}")

if __name__ == "__main__":
    convert_to_yolo_format(data_path)
