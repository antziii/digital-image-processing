# Digital image processing
Angeliki Vasili · Harokopio University of Athens

[Explore the executed notebook](digital_image_processing.ipynb) to compare edge detectors, compression methods and image descriptors across five grayscale images.

![Leaf edges under four Canny settings](canny.png)

The first two Canny runs keep the smoothing scale fixed and vary the thresholds. Compare the first and third runs to isolate the effect of smoothing on fine veins.

## When does compression help?

| Input | Entropy (bits/pixel) | Huffman (bits/pixel) | Huffman ratio | Binary RLE ratio |
|---|---:|---:|---:|---:|
| Airplane | 6.727 | 6.758 | 1.184× | 1.671× |
| Bridge | 7.725 | 7.748 | 1.033× | 0.688× |

Ratios divide original bits by encoded bits. The Huffman estimate assumes 8-bit grayscale and excludes the codebook. Run-length encoding uses a thresholded 1-bit mask and 17 bits per run. It saves space on the airplane mask but expands the bridge mask because its runs average fewer than 17 pixels. These estimates do not measure JPEG file sizes.

## Texture, shape and scale

I compared LBP histograms and HOG vectors after resizing three images to 256 × 256. The parking lot and radiograph had the smallest Euclidean distance within each descriptor (0.181 for LBP and 10.768 for HOG). These distances capture visual patterns. They do not establish semantic similarity. The final section compares four levels of Gaussian and Laplacian pyramids.

## Run

- **Colab** — Upload digital_image_processing.ipynb to a fresh session. Run all cells and select all five JPG/JPEG inputs together when prompted. CPU is sufficient.
- **Local Python** — Keep the five images next to main.py. From that folder run

```bash
python -m pip install -r requirements.txt
python main.py
```

The notebook includes saved plots from a local run. The images were supplied with the coursework. Check redistribution rights before sharing.
