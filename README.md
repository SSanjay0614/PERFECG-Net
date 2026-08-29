# PERFECG-Net: A Lightweight Periodicity-Focused Fetal ECG R-Peak Detection Network

Paper Link: [**"PERFECG-Net: A Lightweight Periodicity-Focused Fetal ECG R-Peak Detection Network"**](https://ieeexplore.ieee.org/document/11480951), published in *IEEE Transactions on Instrumentation and Measurement*, 2026.

## Overview

Reliable detection of fetal R-peaks from abdominal electrocardiography (AECG) is essential for continuous fetal heart rate (FHR) monitoring. **PERFECG-Net** is an ultra-lightweight, end-to-end deep learning framework designed explicitly for real-time edge deployment (such as on ESP32 microcontrollers) while maintaining high clinical accuracy. 

The core innovation is the **Physiologically-Informed Convolutional Bank (PICB)**, which builds multi-scale convolutional kernels aligned directly with physiological fetal heart rate periodicity (110–170 BPM). With fewer than 150K parameters, the model achieves state-of-the-art performance across benchmark datasets (ADFECGDB and BDDB).

## Architecture

![Architecture Overview](image.png)


## Key Features

* **Physiologically-Grounded Design:** Uses multi-period matched-filter convolution kernels derived from normal fetal heart rate limits.
* **Ultra-Lightweight:** Contains $<150\text{K}$ trainable parameters, making it ideal for low-power IoT and wearable medical hardware.
* **High Performance:** Achieves competitive $F_1$-scores ($99.89\%$ on ADFECGDB and $98.83\%$ on BDDB).
* **Edge-Ready:** Fully supports microcontroller quantization (e.g., INT8 deployment on ESP32).

## Citation

If you use this code or reference this methodology in your research, please cite the official paper:

```bibtex
@ARTICLE{11480951,
  author={Ameta, Durgesh and Somasundaram, Sanjay and Srivarshini, S. and Shukla, Amit},
  journal={IEEE Transactions on Instrumentation and Measurement}, 
  title={PERFECG-Net: A Lightweight Periodicity-Focused Fetal ECG R-Peak Detection Network}, 
  year={2026},
  volume={75},
  number={},
  pages={1-11},
  keywords={Filtering;Band-pass filters;Filters;Microcontrollers;Active filters;Matched filters;Circuits and systems;Microprocessors;Notch filters;Central Processing Unit;Abdominal           electrocardiography (AECG);fetal heart rate (FHR);fetal R-peak detection;lightweight neural networks;matched-filter convolution;periodicity modeling},
  doi={10.1109/TIM.2026.3682832}}
