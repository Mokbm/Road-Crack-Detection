# Road crack image integrity

SHA-256 matched all 393 dataset files and the split manifest to the packaging checkpoint. The audited submission contains **379 raster files**, all readable.

| Inventory | Count | Verification |
| --- | ---: | --- |
| Original photographs | 155 | 153 JPEGs at 480 × 320 and two unannotated portrait JPEGs at 320 × 480, 328.jpg and 329.jpg. All are 8-bit and three-channel. |
| MATLAB annotations | 118 | All 118 correspond to 480 × 320 photographs. The documented mismatch for image 042 remains excluded from evaluation. |
| SEG annotations | 118 | All label maps agree with their MATLAB counterparts. |
| Prediction masks | 92 | All masks are 480 × 320, single-channel, and binary with values 0 and 255. Recreated masks matched pixel for pixel. |
| Overlays | 91 | All are 480 × 320 and three-channel. Each matched its original and prediction mask pixel for pixel. |
| Raw Canny edge maps | 22 | All are 480 × 320, single-channel, and binary with values 0 and 255. |
| Research figures | 19 | All decoded successfully. 15 failure catalog entries resolve to 14 unique figures. |
| Total raster files | 379 | 155 JPEGs and 224 PNGs. This counts physical files in the project. |
| Remaining duplicate copies | 1 | One byte-identical pair of current masks, Canny and Morphology for image 025. Failure analysis requires both method-specific paths. |

The split manifest contains 71 development, 23 validation, and 23 test IDs. The upstream image.rar is retained for provenance. Of its 155 members, 152 match the loose originals by SHA-256, and 023.jpg, 028.jpg, and 039.jpg have different decoded pixels. Evaluation uses the loose JPEGs.

The four-method evaluation matched all 96 per-image and summary rows at full precision. The full experiment replay matched 9,361 metric rows and reproduced the retained detector images, sample figure, sensitivity chart, and failure figures. The saved comparison and ablation charts retain their measured timings. The three saved chart files match the packaging checkpoint by SHA-256.
