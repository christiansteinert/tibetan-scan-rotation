#!/bin/bash
python3 image-rotation.py train --data_dir training_data --epochs 3 --batch_size 32 --lr 0.0001 --save_path resnet50_orientation.pth
