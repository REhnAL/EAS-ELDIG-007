# FLOODGATE SYSTEM

## EAS Elektronika Digital 2026

**Muhammad Raihan Alfaridzi**  
**NRP: 2042251007**  
Institut Teknologi Sepuluh Nopember (ITS)

## Deskripsi Proyek

Floodgate System merupakan sistem kendali pintu air
otomatis berbasis STM32 yang mengintegrasikan logika
digital, sensor, aktuator, computer vision, neural
network, dan monitoring secara real-time.

## Hardware

- STM32
- Sensor ultrasonik US100
- Water level sensor
- Float switch
- Servo motor
- LED
- Buzzer
- LCD 16x2 I2C

## Software

- STM32CubeIDE
- Python
- OpenCV
- Scikit-learn
- Neural Network (MLP)
- Serial Communication
- Real-time Dashboard

## Repository Structure

- STM32: Firmware mikrokontroler
- Python_VSCode: Program Python dan hasil pengujian
- Documentation: Laporan dan dokumentasi dashboard

## Neural Network

- Dataset: 2000 samples
- Architecture: 9-32-16-4
- Training: 70%
- Validation: 15%
- Testing: 15%
- Internal testing accuracy: 100%

Evaluation uses a same-session stratified split.
Independent-session testing is still required.

## Communication

- Port: COM8
- Baud rate: 115200

## Academic Purpose

Final project for Digital Electronics, ITS, 2026.
