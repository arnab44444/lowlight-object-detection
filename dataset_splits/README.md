# Splits and corrected labels

Labels and split lists used in all experiments of the paper.

- `splits/train.txt`, `val.txt`, `test.txt`: the fixed random split (3,670 / 1,701 / 1,991 images) used for the main benchmark.
- `splits/official_split_map.json`: image name to `train` / `val` / `test` according to the official ExDark split
  (`Groundtruth/imageclasslist.txt` of the ExDark authors; 2,999 / 1,800 / 2,563 images), used for the robustness check.
- `labels/<split>/*.txt`: YOLO-format boxes (class, x-centre, y-centre, width, height; normalised), converted from the
  ExDark annotations with six label files corrected. Image `2015_05894.jpg` has no box and is excluded.

Class order: 0 Bicycle, 1 Boat, 2 Bottle, 3 Bus, 4 Car, 5 Cat, 6 Chair, 7 Cup, 8 Dog, 9 Motorbike, 10 People, 11 Table.

The images are not included; download ExDark from https://github.com/cs-chan/Exclusively-Dark-Image-Dataset
(Loh and Chan, CVIU 2019) and match images by file name. The labels are derived from the ExDark annotations;
please cite the ExDark paper when using them.
