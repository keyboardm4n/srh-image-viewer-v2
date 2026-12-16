# Image Doctor - Sakhib Ahmed

An image is treated like a patient: **diagnose -> treat -> verify (PSNR)**.
Everything is in `sakhib_ahmed_module.py`; all image processing uses NumPy only.

| Operation | Idea |
|---|---|
| 1. Auto Doctor | checks for salt & pepper, stripes and low contrast, one at a time, and treats each |
| 2. Restoration Challenge | makes the image sick, cures it, shows sick / cured and the PSNR |
| 3. Make it sick | adds Gaussian noise, salt & pepper, stripes or low contrast |
| 4. Contrast Stretch | 1st..99th percentile -> full range |
| 5. Histogram Equalization | LUT from the cumulative histogram |
| 6. Gaussian Blur | separable Gaussian kernel |
| 7. Median Filter | middle value of the neighbourhood |
| 8. Notch Filter | removes spikes in the Fourier spectrum |
| 9. Show Fourier Spectrum | log(1 + abs(F)) |

`test_images/` holds damaged versions of `assets/aperson.tif` to demo each cure
(the app always processes the loaded file, and the course images are clean).
