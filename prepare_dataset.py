"""
Prepare the training data for MaalHub Scan from the ARC-100 dataset (UET Lahore).

1. Download only these product folders from the ARC-100 Google Drive
   (https://github.com/stalhabukhari/ARC  ->  "Dataset" link):  obj7, obj23, obj40, obj80, obj98
2. Extract them into one folder, e.g.  ~/Downloads/ARC
3. Run:   python prepare_dataset.py ~/Downloads/ARC
   -> creates data_pk/<product>/ (about 310 photos each) and prices.csv
"""
import glob, os, re, shutil, csv, sys

PRODUCTS = {7: ('lipton_yellow_label', 650), 23: ('nestle_milk_pak', 330), 40: ('shezan_mango', 90),
            80: ('olpers_1_litre', 330), 98: ('tang', 500)}            # ARC object number -> (name, example price in Rs)

def main():
    root = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else '~/Downloads/ARC')
    rows = []
    for k, (name, price) in PRODUCTS.items():
        dirs = [d for d in glob.glob(os.path.join(root, '*')) if os.path.isdir(d) and re.match(rf'obj{k}(-|$)', os.path.basename(d))]
        files = sorted(f for d in dirs for f in glob.glob(os.path.join(d, '**', '*'), recursive=True)
                       if f.lower().endswith(('.jpg', '.jpeg', '.png')))
        dst = os.path.join('data_pk', name); os.makedirs(dst, exist_ok=True)
        for i, f in enumerate(files): shutil.copy(f, os.path.join(dst, f'{name}_{i:03d}{os.path.splitext(f)[1].lower()}'))
        print(f'obj{k:<3} -> data_pk/{name}: {len(files)} images'); rows.append((name, price))
    with open('prices.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['product', 'price_rs']); w.writerows(rows)
    print('Done. Next:  python train_model.py --data data_pk')

if __name__ == '__main__':
    main()
