# Beyond Achromatic Pixels: Camera-Agnostic Color Constancy via Cross-Camera Color Mapping

Official repository for the AAAI 2027 paper:

**Beyond Achromatic Pixels: Camera-Agnostic Color Constancy via Cross-Camera Color Mapping**  
Shuwei Li\*, Kun Tan\*, Xin Zhang, Xuanhao Qi, Jianxin Lin, Lei Tan†

## Abstract

Learning-based color constancy achieves high accuracy on the cameras seen during training but often generalizes poorly to unseen cameras. To better understand this limitation, we analyze cross-camera color constancy and find that chromatic surface colors are substantially more affected by camera changes, limiting the transferability of learned color-to-illuminant associations across cameras. Motivated by this observation, we propose **CACM**, a camera-agnostic color constancy framework that generalizes to an unseen test camera without requiring its information. During training, CACM first learns a color space mapping between different cameras and illuminants, and performs large-scale online camera augmentation over publicly available cameras, exposing the estimator to diverse real and virtual camera responses. During inference, CACM progressively refines the illuminant estimate so that subsequent predictions operate on increasingly white-balanced inputs. Extensive experiments on standard cross-camera benchmarks demonstrate strong accuracy and generalization performance.

## Status

Code and pretrained models will be released soon.
