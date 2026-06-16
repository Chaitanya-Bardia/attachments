
from flask import Flask, render_template, request, jsonify, send_file, session, redirect, url_for, flash
from werkzeug.utils import secure_filename
from werkzeug.security import generate_password_hash, check_password_hash
import pandas as pd
import os
import cv2
import numpy as np
import uuid
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import torch
import torch.nn as nn
import torchvision.models as models
from datetime import datetime
import sqlite3
import json
import requests
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as ReportImage
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
import albumentations as A
from albumentations.pytorch import ToTensorV2
import torch.nn.functional as F
import math

app = Flask(__name__)
app.secret_key = 'your-secret-key-here'  # Change this in production
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['STATIC_FOLDER'] = 'static'
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Create necessary directories
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
os.makedirs(app.config['STATIC_FOLDER'], exist_ok=True)
os.makedirs('reports', exist_ok=True)

# Device configuration
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# AVR Constants from your avr.py
VEIN_COLOR = (255, 0, 0)
ARTERY_COLOR = (0, 0, 255)
RADIUS = [1.5, 2.2]
RADIUS = list(np.linspace(RADIUS[0], RADIUS[1], int(1+(RADIUS[1]-RADIUS[0])*10)))

# Database setup
def init_db():
    conn = sqlite3.connect('medical_app.db')
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            email TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS analyses (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            analysis_id TEXT UNIQUE NOT NULL,
            filename TEXT NOT NULL,
            avr_ratio REAL,
            cvd_risk TEXT,
            analysis_date TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    ''')
    conn.commit()
    conn.close()

# AVR Functions from your avr.py
# Replace the original AVR functions and AVRAnalysis class with these fixed versions

def optic_disc_center_fixed(img, channel=1, threshold=32):
    """Find optic disc center with better error handling"""
    print(f"Input image shape: {img.shape}")
    print(f"Looking for optic disc in channel {channel}")
    
    # Create a copy to avoid modifying original
    img_copy = img.copy()
    
    # Zero out the specified channel (this seems backwards but matches original)
    img_copy[:, :, channel] = 0
    
    # Convert to grayscale
    gray_image = cv2.cvtColor(img_copy, cv2.COLOR_BGR2GRAY)
    print(f"Grayscale image stats: min={gray_image.min()}, max={gray_image.max()}")
    
    # Apply threshold
    ret, thresh = cv2.threshold(gray_image, threshold, 255, 0)
    print(f"Threshold result: {np.sum(thresh > 0)} white pixels")
    
    # Calculate moments
    moments = cv2.moments(thresh)
    print(f"Moments: m00={moments['m00']}, m10={moments['m10']}, m01={moments['m01']}")
    
    if moments["m00"] == 0:
        print("Warning: No moments found, using image center")
        h, w = img.shape[:2]
        return w//2, h//2
    
    # Calculate center coordinates
    c_x = int(moments["m10"] / moments["m00"])
    c_y = int(moments["m01"] / moments["m00"])
    
    print(f"Optic disc center found at: ({c_x}, {c_y})")
    return c_x, c_y

def get_contour_distances_fixed(img, channel, threshold=32):
    """Get contour distances with debugging"""
    print(f"Getting contour distances for channel {channel}")
    
    # Create zero matrix
    zero_img_matrix = np.zeros(img.shape[0:2], dtype='uint8')
    
    # Split colors
    b, g, r = cv2.split(img)
    print(f"Channel values - B: {b.max()}, G: {g.max()}, R: {r.max()}")
    
    # Create single channel images
    b = cv2.merge([b, zero_img_matrix, zero_img_matrix])
    g = cv2.merge([zero_img_matrix, g, zero_img_matrix])
    r = cv2.merge([zero_img_matrix, zero_img_matrix, r])
    
    # Pick the specified channel
    img_by_channel = [b, g, r]
    contours_img = img_by_channel[channel]
    
    # Find contours
    gray_image = cv2.cvtColor(contours_img, cv2.COLOR_BGR2GRAY)
    ret, binary = cv2.threshold(gray_image, threshold, 255, cv2.THRESH_BINARY)
    
    print(f"Binary image stats: {np.sum(binary > 0)} white pixels")
    
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_NONE)
    print(f"Found {len(contours)} contours")
    
    # Find distances
    points = []
    distances = []
    
    for i, contour in enumerate(contours):
        if len(contour) < 2:
            continue
            
        # Reshape contour
        a = np.reshape(contour, (contour.shape[0], 2))
        
        # Compute distance matrix
        dist_matrix = np.linalg.norm(a - a[:, None], axis=-1)
        
        if dist_matrix.shape[0] > 1:
            max_dist = np.amax(dist_matrix)
            distances.append(max_dist)
            
            # Get points with max distance
            positions = np.where(dist_matrix == np.amax(max_dist))
            _aux = a[np.array(positions)[0]]
            points.append([_aux[0], _aux[1]])
            
            print(f"Contour {i}: {len(contour)} points, max distance: {max_dist:.2f}")
    
    print(f"Total valid measurements: {len(distances)}")
    return points, distances

def calculate_avr_fixed(av_image, od_labels, av_labels, file, radius):
    """Fixed version of calculate_avr with proper circle drawing"""
    print(f"\n=== Processing radius {radius} ===")
    print(f"Image shapes - AV: {av_image.shape}, OD: {od_labels.shape}, AV_labels: {av_labels.shape}")
    
    df = pd.DataFrame()
    
    # Find optic disc center using the fixed function
    c_x, c_y = optic_disc_center_fixed(od_labels, channel=1)
    
    # Get optic disc size for radius calculation using channel 2 (blue)
    p, d = get_contour_distances_fixed(od_labels, channel=2)
    
    if len(d) == 0:
        print("No optic disc boundary found, using default radius")
        base_radius = 50  # Default radius in pixels
    else:
        base_radius = d[0] / 2
        print(f"Base radius from optic disc: {base_radius:.2f}")
    
    # Calculate circle radius for this analysis radius
    circle_radius = int(base_radius * radius)
    print(f"Circle radius for analysis: {circle_radius}")
    
    # Center coordinates
    center_coordinates = (c_x, c_y)
    
    # Colors and thickness
    color = (255, 255, 255)
    thickness = 2
    
    # Draw circle on the result image - THIS IS KEY FOR VISUALIZATION
    cv2.circle(av_image, center_coordinates, circle_radius, color, thickness)
    print(f"Drew circle at {center_coordinates} with radius {circle_radius}")
    
    # Create circle mask for intersection
    img_circle = cv2.circle(np.zeros(od_labels.shape, dtype='uint8'), 
                           center_coordinates, circle_radius, color, thickness)
    
    # Process A/V labels
    zero_img_matrix = np.zeros(av_labels.shape[0:2], dtype='uint8')
    b, g, r = cv2.split(av_labels)
    
    # Create single channel images
    b_img = cv2.merge([b, zero_img_matrix, zero_img_matrix])
    r_img = cv2.merge([zero_img_matrix, zero_img_matrix, r])
    
    print(f"AV channel stats - B: {b.max()}, R: {r.max()}")
    
    # Intersect circle with vessels
    b_slices = np.multiply(img_circle / 255, b_img)
    b_slices = b_slices.astype(np.uint8)
    b_slices = cv2.merge([b_slices[:, :, 0], b_slices[:, :, 0], b_slices[:, :, 0]])
    
    r_slices = np.multiply(img_circle / 255, r_img)
    r_slices = r_slices.astype(np.uint8)
    r_slices = cv2.merge([r_slices[:, :, 2], r_slices[:, :, 2], r_slices[:, :, 2]])
    
    # Process veins (blue channel)
    print("Processing veins...")
    p_veins, d_veins = get_contour_distances_fixed(b_slices, channel=1)
    if len(p_veins) > 0:
        av_image = draw_lines(p_veins, av_image, color=VEIN_COLOR)
        df_aux = pd.DataFrame({
            'file': [file] * len(d_veins),
            'category': ['vein'] * len(d_veins),
            'radius': [radius] * len(d_veins),
            'points': p_veins,
            'distance': d_veins
        })
        df = pd.concat([df, df_aux])
    
    # Process arteries (red channel)
    print("Processing arteries...")
    p_arteries, d_arteries = get_contour_distances_fixed(r_slices, channel=1)
    if len(p_arteries) > 0:
        av_image = draw_lines(p_arteries, av_image, color=ARTERY_COLOR)
        df_aux = pd.DataFrame({
            'file': [file] * len(d_arteries),
            'category': ['artery'] * len(d_arteries),
            'radius': [radius] * len(d_arteries),
            'points': p_arteries,
            'distance': d_arteries
        })
        df = pd.concat([df, df_aux])
    
    print(f"Found {len(d_veins)} vein measurements and {len(d_arteries)} artery measurements")
    print(f"Total measurements for this radius: {len(df)}")
    
    return av_image, df
def draw_lines(points, img, color=(255, 255, 255), thickness=2):
    for point in points:
        # Start coordinate, here (0, 0)
        # represents the top left corner of image
        start_point = (point[0][0], point[0][1])

        # End coordinate, here (250, 250)
        # represents the bottom right corner of image
        end_point = (point[1][0], point[1][1])

        # Using cv2.line() method
        # Draw a diagonal green line with thickness of 9 px
        img = cv2.line(img, start_point, end_point, color, thickness)

    return img
def debug_optic_disc_detection(optic_disc_labels):
    """Debug function to check what's in the optic disc labels"""
    print("=== Debugging Optic Disc Labels ===")
    print(f"Image shape: {optic_disc_labels.shape}")
    print(f"Image dtype: {optic_disc_labels.dtype}")
    
    for channel in range(3):
        channel_data = optic_disc_labels[:,:,channel]
        unique_vals = np.unique(channel_data)
        nonzero_count = np.sum(channel_data > 0)
        print(f"Channel {channel}: unique values = {unique_vals}, nonzero pixels = {nonzero_count}")
        
        if nonzero_count > 0:
            # Find center of mass for this channel
            moments = cv2.moments(channel_data)
            if moments["m00"] > 0:
                cx = int(moments["m10"] / moments["m00"])
                cy = int(moments["m01"] / moments["m00"])
                print(f"  Center of mass: ({cx}, {cy})")

def create_better_optic_disc_labels(fundus_image, optic_disc_mask):
    """Create optic disc labels that will definitely work with the AVR algorithm"""
    h, w = fundus_image.shape[:2]
    
    # Find the center and radius of the optic disc mask
    moments = cv2.moments(optic_disc_mask.astype(np.uint8))
    if moments["m00"] == 0:
        print("ERROR: No optic disc mask found!")
        return None
        
    center_x = int(moments["m10"] / moments["m00"])
    center_y = int(moments["m01"] / moments["m00"])
    
    # Calculate radius from the mask area
    area = np.sum(optic_disc_mask)
    radius = int(np.sqrt(area / np.pi))
    
    print(f"Optic disc - Center: ({center_x}, {center_y}), Radius: {radius}, Area: {area}")
    
    # Create the labels image
    optic_disc_labels = np.zeros((h, w, 3), dtype=np.uint8)
    
    # Method 1: Fill the entire disc area in green channel
    optic_disc_labels[optic_disc_mask == 1, 1] = 255  # Green channel
    
    # Method 2: Create a circular boundary in blue channel for radius calculation
    # Draw a filled circle slightly larger than the detected disc
    boundary_radius = int(radius * 1.2)  # 20% larger for boundary detection
    cv2.circle(optic_disc_labels, (center_x, center_y), boundary_radius, (0, 0, 255), -1)  # Blue channel filled
    
    print(f"Created optic disc labels with boundary radius: {boundary_radius}")
    
    return optic_disc_labels

def calculate_avr_working(av_image, od_labels, av_labels, file, radius):
    """Working version of calculate_avr with guaranteed circle drawing"""
    print(f"\n=== Processing radius {radius} ===")
    
    # Debug the inputs
    debug_optic_disc_detection(od_labels)
    
    df = pd.DataFrame()
    
    # Try to find optic disc center using multiple methods
    center_found = False
    c_x, c_y = 0, 0
    base_radius = 50
    
    # Method 1: Use green channel (original method)
    try:
        c_x, c_y = optic_disc_center_fixed(od_labels, channel=1)
        if c_x > 0 and c_y > 0:
            center_found = True
            print(f" Center found using green channel: ({c_x}, {c_y})")
    except:
        print(" Failed to find center using green channel")
    
    # Method 2: Use blue channel for boundary
    if not center_found:
        try:
            p, d = get_contour_distances_fixed(od_labels, channel=2)
            if len(d) > 0:
                # Use the largest contour
                base_radius = d[0] / 2
                print(f" Base radius from blue channel: {base_radius}")
                
                # Find center from blue channel
                blue_channel = od_labels[:,:,2]
                moments = cv2.moments(blue_channel)
                if moments["m00"] > 0:
                    c_x = int(moments["m10"] / moments["m00"])
                    c_y = int(moments["m01"] / moments["m00"])
                    center_found = True
                    print(f" Center found using blue channel: ({c_x}, {c_y})")
        except:
            print(" Failed to find center using blue channel")
    
    # Method 3: Use image center as fallback
    if not center_found:
        h, w = av_image.shape[:2]
        c_x, c_y = w//2, h//2
        base_radius = min(h, w) // 8
        print(f" Using image center as fallback: ({c_x}, {c_y}), radius: {base_radius}")
    
    # Calculate analysis radius
    circle_radius = int(base_radius * radius)
    print(f"Analysis circle radius: {circle_radius}")
    
    # Ensure minimum radius
    if circle_radius < 10:
        circle_radius = 50
        print(f"Radius too small, using minimum: {circle_radius}")
    
    # Draw the circle - THIS IS CRUCIAL FOR VISUALIZATION
    center_coordinates = (c_x, c_y)
    color = (255, 255, 255)  # White circle
    thickness = 2
    
    # Draw on the result image
    cv2.circle(av_image, center_coordinates, circle_radius, color, thickness)
    print(f" Drew circle at {center_coordinates} with radius {circle_radius}")
    
    # Create mask for vessel intersection
    img_circle = np.zeros(av_labels.shape, dtype='uint8')
    cv2.circle(img_circle, center_coordinates, circle_radius, (255, 255, 255), thickness)
    
    # Process vessels at this radius
    zero_img_matrix = np.zeros(av_labels.shape[0:2], dtype='uint8')
    b, g, r = cv2.split(av_labels)
    
    print(f"Vessel channel stats - Blue (veins): max={b.max()}, Red (arteries): max={r.max()}")
    
    # Create vessel channel images
    b_img = cv2.merge([b, zero_img_matrix, zero_img_matrix])
    r_img = cv2.merge([zero_img_matrix, zero_img_matrix, r])
    
    # Intersect vessels with circle
    circle_mask = (img_circle[:,:,0] > 0).astype(np.float32)
    
    # For veins (blue channel)
    b_intersection = b_img.copy()
    b_intersection[:,:,0] = (b_intersection[:,:,0].astype(np.float32) * circle_mask).astype(np.uint8)
    
    # For arteries (red channel)  
    r_intersection = r_img.copy()
    r_intersection[:,:,2] = (r_intersection[:,:,2].astype(np.float32) * circle_mask).astype(np.uint8)
    
    # Find vessel intersections
    vein_pixels = np.sum(b_intersection[:,:,0] > 128)
    artery_pixels = np.sum(r_intersection[:,:,2] > 128)
    
    print(f"Vessel intersections - Veins: {vein_pixels} pixels, Arteries: {artery_pixels} pixels")
    
    # Process veins
    if vein_pixels > 0:
        try:
            p_veins, d_veins = get_contour_distances_fixed(b_intersection, channel=0)
            if len(p_veins) > 0:
                av_image = draw_lines(p_veins, av_image, color=VEIN_COLOR)
                df_aux = pd.DataFrame({
                    'file': [file] * len(d_veins),
                    'category': ['vein'] * len(d_veins),
                    'radius': [radius] * len(d_veins),
                    'points': p_veins,
                    'distance': d_veins
                })
                df = pd.concat([df, df_aux])
                print(f" Added {len(d_veins)} vein measurements")
        except Exception as e:
            print(f" Error processing veins: {e}")
    
    # Process arteries
    if artery_pixels > 0:
        try:
            p_arteries, d_arteries = get_contour_distances_fixed(r_intersection, channel=2)
            if len(p_arteries) > 0:
                av_image = draw_lines(p_arteries, av_image, color=ARTERY_COLOR)
                df_aux = pd.DataFrame({
                    'file': [file] * len(d_arteries),
                    'category': ['artery'] * len(d_arteries),
                    'radius': [radius] * len(d_arteries),
                    'points': p_arteries,
                    'distance': d_arteries
                })
                df = pd.concat([df, df_aux])
                print(f" Added {len(d_arteries)} artery measurements")
        except Exception as e:
            print(f" Error processing arteries: {e}")
    
    print(f"Total measurements for radius {radius}: {len(df)}")
    return av_image, df
# # Updated AVR Analysis class
# class AVRAnalysis:
#     def __init__(self, model_path=None):
#         self.segmentation_model = ResNetUNet().to(DEVICE)
        
#         if model_path and os.path.exists(model_path):
#             try:
#                 self.segmentation_model.load_state_dict(
#                     torch.load(model_path, map_location=DEVICE, weights_only=False)
#                 )
#                 print(f" Optic disc segmentation model loaded from {model_path}")
#             except Exception as e:
#                 print(f" Could not load model from {model_path}: {e}")
#         else:
#             print(" Using randomly initialized model - please provide trained model path")
            
#         self.segmentation_model.eval()
        
#     def preprocess_image(self, image_array, target_size=(256, 256)):
#         """Preprocess image for segmentation model maintaining aspect ratio"""
#         h, w = image_array.shape[:2]
        
#         # Resize while maintaining aspect ratio
#         scale = min(target_size[0]/h, target_size[1]/w)
#         new_h, new_w = int(h * scale), int(w * scale)
        
#         # Resize image
#         image_resized = cv2.resize(image_array, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
#         # Pad to target size
#         image_padded = np.zeros((target_size[0], target_size[1], 3), dtype=np.uint8)
#         y_offset = (target_size[0] - new_h) // 2
#         x_offset = (target_size[1] - new_w) // 2
#         image_padded[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = image_resized
        
#         transform = A.Compose([
#             A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
#             ToTensorV2(),
#         ])
        
#         augmented = transform(image=image_padded)
#         return augmented["image"].unsqueeze(0).to(DEVICE), (scale, x_offset, y_offset, new_w, new_h)
    
#     def predict_optic_disc(self, image_tensor, original_shape, transform_params):
#         """Predict optic disc and cup segmentation and transform back to original size"""
#         with torch.no_grad():
#             output = self.segmentation_model(image_tensor)
#             pred_masks = output.cpu().squeeze().numpy()
            
#             if len(pred_masks.shape) == 3:
#                 disc_mask = (pred_masks[0] > 0.5).astype(np.uint8)
#                 cup_mask = (pred_masks[1] > 0.5).astype(np.uint8)
#             else:
#                 disc_mask = (pred_masks > 0.5).astype(np.uint8)
#                 cup_mask = np.zeros_like(disc_mask)
            
#             # Transform masks back to original image size
#             scale, x_offset, y_offset, new_w, new_h = transform_params
            
#             # Extract the relevant part of the mask (remove padding)
#             disc_mask_cropped = disc_mask[y_offset:y_offset+new_h, x_offset:x_offset+new_w]
#             cup_mask_cropped = cup_mask[y_offset:y_offset+new_h, x_offset:x_offset+new_w]
            
#             # Resize back to original dimensions WITHOUT transposing
#             original_h, original_w = original_shape[:2]
#             disc_mask_original = cv2.resize(disc_mask_cropped, (original_w, original_h), 
#                                           interpolation=cv2.INTER_NEAREST)
#             cup_mask_original = cv2.resize(cup_mask_cropped, (original_w, original_h), 
#                                          interpolation=cv2.INTER_NEAREST)
            
#             return disc_mask_original, cup_mask_original
    
#     # def calculate_avr_ratio_proper(self, fundus_image, av_classification_image, optic_disc_mask, optic_cup_mask=None):
#     #     """Calculate AVR ratio with detailed debugging"""
#     #     print("\n=== Starting AVR Calculation ===")
        
#     #     # Resize A/V classification to match fundus image
#     #     h, w = fundus_image.shape[:2]
#     #     av_resized = cv2.resize(av_classification_image, (w, h), interpolation=cv2.INTER_NEAREST)
        
#     #     # Create proper optic disc labels for calculate_avr function
#     #     if optic_cup_mask is None:
#     #         optic_cup_mask = np.zeros_like(optic_disc_mask)
        
#     #     # Create the optic disc labels in the correct format
#     #     optic_disc_labels = np.zeros((h, w, 3), dtype=np.uint8)
        
#     #     # For the original algorithm to work, we need:
#     #     # - Green channel (1): should contain the optic disc area 
#     #     # - Blue channel (2): should contain the optic cup or disc boundary
#     #     optic_disc_labels[optic_disc_mask == 1, 1] = 255  # Green channel for disc
#     #     optic_disc_labels[optic_disc_mask == 1, 2] = 255  # Blue channel for disc boundary
        
#     #     print(f"Optic disc labels - Green channel: {np.sum(optic_disc_labels[:,:,1] > 0)} pixels")
#     #     print(f"Optic disc labels - Blue channel: {np.sum(optic_disc_labels[:,:,2] > 0)} pixels")
        
#     #     # Convert all images to BGR format
#     #     fundus_bgr = cv2.cvtColor(fundus_image, cv2.COLOR_RGB2BGR)
#     #     av_bgr = cv2.cvtColor(av_resized, cv2.COLOR_RGB2BGR)
        
#     #     print(f"AV classification stats:")
#     #     print(f"  Red channel (arteries): {np.sum(av_bgr[:,:,2] > 128)} pixels")
#     #     print(f"  Blue channel (veins): {np.sum(av_bgr[:,:,0] > 128)} pixels")
        
#     #     # Initialize results
#     #     df_results = pd.DataFrame()
#     #     result_image = fundus_bgr.copy()
        
#     #     # Process each radius using the fixed function
#     #     for radius in RADIUS:
#     #         try:
#     #             print(f"\n--- Processing radius {radius} ---")
#     #             result_image, _df = calculate_avr_fixed(result_image, optic_disc_labels, av_bgr, "analysis", radius)
#     #             if len(_df) > 0:
#     #                 df_results = pd.concat([df_results, _df])
#     #                 print(f"Added {len(_df)} measurements for radius {radius}")
#     #             else:
#     #                 print(f"No measurements found for radius {radius}")
#     #         except Exception as e:
#     #             print(f"Error processing radius {radius}: {e}")
#     #             import traceback
#     #             traceback.print_exc()
#     #             continue
        
#     #     # Calculate final AVR
#     #     if len(df_results) > 0:
#     #         try:
#     #             print(f"\n=== Final AVR Calculation ===")
#     #             print(f"Total measurements: {len(df_results)}")
#     #             print("Summary by category and radius:")
#     #             summary = df_results.groupby(['category', 'radius']).size()
#     #             print(summary)
                
#     #             avr_ratio = avr_calculation(df_results, radius=RADIUS)
#     #             print(f"Final AVR ratio: {avr_ratio}")
#     #         except Exception as e:
#     #             print(f"Error in final AVR calculation: {e}")
#     #             import traceback
#     #             traceback.print_exc()
#     #             avr_ratio = 1.0
#     #     else:
#     #         print("No measurements found, using default AVR ratio")
#     #         avr_ratio = 1.0
        
#     #     return avr_ratio, result_image
#     def preprocess_image_fixed(self, image_array, target_size=(256, 256)):
#         """Fixed preprocessing that maintains proper orientation"""
#         h, w = image_array.shape[:2]
#         print(f"Original image shape: {h}x{w}")
        
#         # Resize while maintaining aspect ratio WITHOUT any rotation/flipping
#         scale = min(target_size[0]/h, target_size[1]/w)
#         new_h, new_w = int(h * scale), int(w * scale)
        
#         # Use INTER_LINEAR for better quality
#         image_resized = cv2.resize(image_array, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        
#         # Pad to target size - center the image
#         image_padded = np.zeros((target_size[0], target_size[1], 3), dtype=np.uint8)
#         y_offset = (target_size[0] - new_h) // 2
#         x_offset = (target_size[1] - new_w) // 2
#         image_padded[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = image_resized
        
#         # Normalize for model input
#         transform = A.Compose([
#             A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
#             ToTensorV2(),
#         ])
        
#         augmented = transform(image=image_padded)
#         return augmented["image"].unsqueeze(0).to(DEVICE), (scale, x_offset, y_offset, new_w, new_h)

#     def predict_optic_disc_fixed(self, image_tensor, original_shape, transform_params):
#         """Fixed prediction that maintains correct orientation"""
#         with torch.no_grad():
#             output = self.segmentation_model(image_tensor)
#             pred_masks = output.cpu().squeeze().numpy()
            
#             print(f"Model output shape: {pred_masks.shape}")
            
#             if len(pred_masks.shape) == 3:
#                 disc_mask = (pred_masks[0] > 0.5).astype(np.uint8)
#                 cup_mask = (pred_masks[1] > 0.5).astype(np.uint8)
#             else:
#                 disc_mask = (pred_masks > 0.5).astype(np.uint8)
#                 cup_mask = np.zeros_like(disc_mask)
            
#             print(f"Disc mask shape before transform: {disc_mask.shape}")
#             print(f"Disc mask unique values: {np.unique(disc_mask)}")
#             print(f"Disc mask pixels: {np.sum(disc_mask)}")
            
#             # Transform masks back to original image size
#             scale, x_offset, y_offset, new_w, new_h = transform_params
            
#             # Remove padding first
#             disc_mask_cropped = disc_mask[y_offset:y_offset+new_h, x_offset:x_offset+new_w]
#             cup_mask_cropped = cup_mask[y_offset:y_offset+new_h, x_offset:x_offset+new_w]
            
#             print(f"After cropping: {disc_mask_cropped.shape}")
            
#             # Resize back to original dimensions - CRITICAL: maintain aspect ratio
#             original_h, original_w = original_shape[:2]
            
#             # Use INTER_NEAREST to preserve binary mask values
#             disc_mask_original = cv2.resize(disc_mask_cropped, (original_w, original_h), 
#                                         interpolation=cv2.INTER_NEAREST)
#             cup_mask_original = cv2.resize(cup_mask_cropped, (original_w, original_h), 
#                                         interpolation=cv2.INTER_NEAREST)
            
#             print(f"Final mask shape: {disc_mask_original.shape}")
#             print(f"Final mask pixels: {np.sum(disc_mask_original)}")
            
#             # Check if mask needs orientation correction
#             disc_moments = cv2.moments(disc_mask_original.astype(np.uint8))
#             if disc_moments["m00"] > 0:
#                 # Calculate centroid
#                 cx = int(disc_moments["m10"] / disc_moments["m00"])
#                 cy = int(disc_moments["m01"] / disc_moments["m00"])
#                 print(f"Detected optic disc center: ({cx}, {cy})")
                
#                 # Calculate the bounding box to check orientation
#                 contours, _ = cv2.findContours(disc_mask_original, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#                 if contours:
#                     largest_contour = max(contours, key=cv2.contourArea)
#                     x, y, bbox_w, bbox_h = cv2.boundingRect(largest_contour)
#                     aspect_ratio = bbox_w / bbox_h
#                     print(f"Bounding box: {bbox_w}x{bbox_h}, aspect ratio: {aspect_ratio:.2f}")
                    
#                     # If aspect ratio is too far from 1, the segmentation might be wrong
#                     if aspect_ratio > 2.0 or aspect_ratio < 0.5:
#                         print(f"  Warning: Unusual optic disc aspect ratio: {aspect_ratio:.2f}")
            
#             return disc_mask_original, cup_mask_original

#     def create_corrected_optic_disc_labels(fundus_image, optic_disc_mask):
#         """Create optic disc labels with orientation validation"""
#         h, w = fundus_image.shape[:2]
        
#         # Validate the mask first
#         if np.sum(optic_disc_mask) == 0:
#             print("ERROR: Empty optic disc mask!")
#             return None
        
#         # Find moments and center
#         moments = cv2.moments(optic_disc_mask.astype(np.uint8))
#         if moments["m00"] == 0:
#             print("ERROR: Cannot calculate optic disc center!")
#             return None
            
#         center_x = int(moments["m10"] / moments["m00"])
#         center_y = int(moments["m01"] / moments["m00"])
        
#         # Calculate area and equivalent radius
#         area = np.sum(optic_disc_mask)
#         radius = int(np.sqrt(area / np.pi))
        
#         print(f"Optic disc analysis:")
#         print(f"  Center: ({center_x}, {center_y})")
#         print(f"  Area: {area} pixels")
#         print(f"  Equivalent radius: {radius} pixels")
#         print(f"  Image center: ({w//2}, {h//2})")
        
#         # Check if the detected center is reasonable (should be roughly in center region)
#         center_distance = np.sqrt((center_x - w//2)**2 + (center_y - h//2)**2)
#         max_expected_distance = min(w, h) // 3
        
#         if center_distance > max_expected_distance:
#             print(f"  Warning: Optic disc center seems off-center (distance: {center_distance:.1f})")
            
#             # Try to find the actual optic disc by looking for bright regions in fundus image
#             gray_fundus = cv2.cvtColor(fundus_image, cv2.COLOR_RGB2GRAY)
            
#             # Find bright regions
#             _, bright_mask = cv2.threshold(gray_fundus, np.percentile(gray_fundus, 95), 255, cv2.THRESH_BINARY)
            
#             # Find contours of bright regions
#             bright_contours, _ = cv2.findContours(bright_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
#             if bright_contours:
#                 # Find the most central bright region
#                 best_contour = None
#                 best_distance = float('inf')
                
#                 for contour in bright_contours:
#                     M = cv2.moments(contour)
#                     if M["m00"] > 100:  # Minimum area threshold
#                         cx = int(M["m10"] / M["m00"])
#                         cy = int(M["m01"] / M["m00"])
#                         distance = np.sqrt((cx - w//2)**2 + (cy - h//2)**2)
                        
#                         if distance < best_distance:
#                             best_distance = distance
#                             best_contour = contour
                
#                 if best_contour is not None:
#                     M = cv2.moments(best_contour)
#                     center_x = int(M["m10"] / M["m00"])
#                     center_y = int(M["m01"] / M["m00"])
#                     area = cv2.contourArea(best_contour)
#                     radius = int(np.sqrt(area / np.pi))
#                     print(f"  Corrected center using bright regions: ({center_x}, {center_y})")
#                     print(f"  Corrected radius: {radius}")
        
#         # Create the labels image
#         optic_disc_labels = np.zeros((h, w, 3), dtype=np.uint8)
        
#         # Use the corrected/validated parameters
#         # Fill green channel with the original mask
#         optic_disc_labels[optic_disc_mask == 1, 1] = 255
        
#         # Create a cleaner circular boundary in blue channel
#         cv2.circle(optic_disc_labels, (center_x, center_y), radius, (0, 0, 255), -1)
        
#         print(f"Created optic disc labels:")
#         print(f"  Green channel pixels: {np.sum(optic_disc_labels[:,:,1] > 0)}")
#         print(f"  Blue channel pixels: {np.sum(optic_disc_labels[:,:,2] > 0)}")
        
#         return optic_disc_labels
#     def calculate_avr_ratio_proper(self, fundus_image, av_classification_image, optic_disc_mask, optic_cup_mask=None):
#         """Calculate AVR ratio with guaranteed working circle detection"""
#         print("\n=== Starting AVR Calculation with Fixed Method ===")
        
#         # Resize A/V classification to match fundus image
#         h, w = fundus_image.shape[:2]
#         av_resized = cv2.resize(av_classification_image, (w, h), interpolation=cv2.INTER_NEAREST)
        
#         # Create better optic disc labels
#         optic_disc_labels = create_better_optic_disc_labels(fundus_image, optic_disc_mask)
#         if optic_disc_labels is None:
#             print("ERROR: Could not create optic disc labels")
#             return 1.0, cv2.cvtColor(fundus_image, cv2.COLOR_RGB2BGR)
        
#         # Convert images to BGR
#         fundus_bgr = cv2.cvtColor(fundus_image, cv2.COLOR_RGB2BGR)
#         av_bgr = cv2.cvtColor(av_resized, cv2.COLOR_RGB2BGR)
        
#         # Initialize results
#         df_results = pd.DataFrame()
#         result_image = fundus_bgr.copy()
        
#         # Process each radius
#         for radius in RADIUS:
#             try:
#                 result_image, _df = calculate_avr_working(result_image, optic_disc_labels, av_bgr, "analysis", radius)
#                 if len(_df) > 0:
#                     df_results = pd.concat([df_results, _df])
#                     print(f" Added {len(_df)} measurements for radius {radius}")
#             except Exception as e:
#                 print(f" Error processing radius {radius}: {e}")
#                 import traceback
#                 traceback.print_exc()
        
#         # Calculate final AVR
#         if len(df_results) > 0:
#             try:
#                 print(f"\n=== Final AVR Calculation ===")
#                 print(f"Total measurements: {len(df_results)}")
                
#                 # Show breakdown by category
#                 summary = df_results.groupby('category')['distance'].agg(['count', 'mean', 'std'])
#                 print("Measurements by category:")
#                 print(summary)
                
#                 avr_ratio = avr_calculation(df_results, radius=RADIUS)
#                 print(f" Final AVR ratio: {avr_ratio}")
#             except Exception as e:
#                 print(f" Error in final AVR calculation: {e}")
#                 avr_ratio = 0.8  # Use a more realistic default
#         else:
#             print(" No measurements found")
#             avr_ratio = 0.8  # Use a more realistic default
        
#         return avr_ratio, result_image
    
#     def classify_cvd_risk(self, avr_ratio):
#         """Classify cardiovascular disease risk based on AVR ratio"""
#         if avr_ratio >= 0.7:
#             return {
#                 "risk_level": "Low",
#                 "severity": "Normal",
#                 "description": "Normal arteriovenous ratio",
#                 "recommendation": "Continue regular health monitoring",
#                 "emoji": ""
#             }
#         elif avr_ratio >= 0.5:
#             return {
#                 "risk_level": "Moderate",
#                 "severity": "Mild Risk",
#                 "description": "Slightly decreased AVR ratio",
#                 "recommendation": "Monitor blood pressure and consider lifestyle changes",
#                 "emoji": ""
#             }
#         else:
#             return {
#                 "risk_level": "High",
#                 "severity": "High Risk",
#                 "description": "Significantly decreased AVR ratio",
#                 "recommendation": "Consult cardiologist immediately for comprehensive evaluation",
#                 "emoji": "🚨"
#             }
    
#     def create_visualization_proper(self, fundus_image, av_image, optic_disc_mask, result_image, avr_ratio, cvd_analysis, result_id):
#         """Create visualization exactly like the original Streamlit output"""
#         fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
#         # Convert result_image from BGR to RGB for display
#         result_image_rgb = cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB)
        
#         # Create optic disc visualization (overlay on fundus image)
#         optic_disc_viz = fundus_image.copy()
        
#         # Create colored overlay for optic disc
#         disc_overlay = np.zeros_like(fundus_image)
#         disc_overlay[optic_disc_mask == 1] = [0, 255, 0]  # Green for optic disc
        
#         # Blend with original image
#         alpha = 0.4
#         optic_disc_viz = cv2.addWeighted(optic_disc_viz, 1-alpha, disc_overlay, alpha, 0)
        
#         # Add contour for better visibility
#         contours, _ = cv2.findContours(optic_disc_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
#         for contour in contours:
#             cv2.drawContours(optic_disc_viz, [contour], -1, (0, 255, 0), 2)
        
#         # Row 1: Input images
#         axes[0, 0].imshow(fundus_image)
#         axes[0, 0].set_title("Original Fundus Image", fontsize=14, fontweight='bold')
#         axes[0, 0].axis('off')
        
#         axes[0, 1].imshow(av_image)
#         axes[0, 1].set_title("Arteries/Veins Classification", fontsize=14, fontweight='bold')
#         axes[0, 1].axis('off')
        
#         axes[0, 2].imshow(optic_disc_viz)
#         axes[0, 2].set_title("Optic Disc Segmentation", fontsize=14, fontweight='bold')
#         axes[0, 2].axis('off')
        
#         # Row 2: Analysis results
#         # This should now show the concentric circles and vessel measurements
#         axes[1, 0].imshow(result_image_rgb)
#         axes[1, 0].set_title("AVR Analysis Result", fontsize=14, fontweight='bold')
#         axes[1, 0].axis('off')
        
#         # Combined analysis
#         combined = fundus_image.copy()
#         av_bgr = cv2.cvtColor(av_image, cv2.COLOR_RGB2BGR)
        
#         # Overlay vessels
#         artery_mask = av_bgr[:,:,2] > 128
#         vein_mask = av_bgr[:,:,0] > 128
#         combined[artery_mask] = [255, 0, 0]  # Red for arteries
#         combined[vein_mask] = [0, 0, 255]    # Blue for veins
        
#         # Overlay optic disc boundary
#         combined[optic_disc_mask == 1] = [0, 255, 0]  # Green for optic disc boundary
        
#         axes[1, 1].imshow(combined)
#         axes[1, 1].set_title("Vessels + Optic Disc Analysis", fontsize=14, fontweight='bold')
#         axes[1, 1].axis('off')
        
#         # Analysis Report
#         axes[1, 2].text(0.05, 0.95, f"CVD Risk: {cvd_analysis['risk_level']}", 
#                         fontsize=16, fontweight='bold', transform=axes[1, 2].transAxes, color='darkred')
#         axes[1, 2].text(0.05, 0.85, f"Severity: {cvd_analysis['severity']}", 
#                         fontsize=14, fontweight='bold', transform=axes[1, 2].transAxes, color='red')
#         axes[1, 2].text(0.05, 0.75, f"Risk Level: {cvd_analysis['risk_level']} {cvd_analysis['emoji']}", 
#                         fontsize=14, fontweight='bold', transform=axes[1, 2].transAxes, color='orange')
        
#         axes[1, 2].text(0.05, 0.65, f"AVR Ratio: {avr_ratio:.4f}", 
#                         fontsize=14, fontweight='bold', transform=axes[1, 2].transAxes)
        
#         # Calculate and display disc area
#         optic_disc_area = np.sum(optic_disc_mask)
#         axes[1, 2].text(0.05, 0.55, f"Disc Area: {optic_disc_area} pixels", 
#                         fontsize=12, transform=axes[1, 2].transAxes)
        
#         axes[1, 2].text(0.05, 0.45, "Recommendation:", fontsize=12, fontweight='bold',
#                         transform=axes[1, 2].transAxes)
#         axes[1, 2].text(0.05, 0.35, f"{cvd_analysis['recommendation']}", fontsize=10,
#                         transform=axes[1, 2].transAxes, wrap=True)
        
#         axes[1, 2].text(0.05, 0.15, f"Description: {cvd_analysis['description']}", fontsize=10,
#                         transform=axes[1, 2].transAxes, wrap=True)
        
#         axes[1, 2].set_title("CVD Risk Analysis Report", fontsize=14, fontweight='bold')
#         axes[1, 2].axis('off')
#         axes[1, 2].set_xlim(0, 1)
#         axes[1, 2].set_ylim(0, 1)
        
#         plt.tight_layout()
        
#         # Save visualization
#         visualization_path = os.path.join(app.config['STATIC_FOLDER'], f"avr_analysis_{result_id}.png")
#         fig.savefig(visualization_path, dpi=150, bbox_inches='tight')
#         plt.close(fig)
        
#         return f"static/avr_analysis_{result_id}.png"


class AVRAnalysis:
    def __init__(self, model_path=None):
        self.segmentation_model = ResNetUNet().to(DEVICE)
        if model_path and os.path.exists(model_path):
            try:
                self.segmentation_model.load_state_dict(
                    torch.load(model_path, map_location=DEVICE, weights_only=False)
                )
                print(f"Optic disc segmentation model loaded from {model_path}")
            except Exception as e:
                print(f"Could not load model from {model_path}: {e}")
        else:
            print("Using randomly initialized model - please provide trained model path")
        self.segmentation_model.eval()

    def preprocess_image(self, image_array, target_size=(256, 256)):
        h, w = image_array.shape[:2]
        scale = min(target_size[0]/h, target_size[1]/w)
        new_h, new_w = int(h * scale), int(w * scale)
        image_resized = cv2.resize(image_array, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        image_padded = np.zeros((target_size[0], target_size[1], 3), dtype=np.uint8)
        y_offset = (target_size[0] - new_h) // 2
        x_offset = (target_size[1] - new_w) // 2
        image_padded[y_offset:y_offset+new_h, x_offset:x_offset+new_w] = image_resized
        transform = A.Compose([
            A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ToTensorV2(),
        ])
        augmented = transform(image=image_padded)
        return augmented["image"].unsqueeze(0).to(DEVICE), (scale, x_offset, y_offset, new_w, new_h)

    def predict_optic_disc(self, image_tensor, original_shape, transform_params):
        with torch.no_grad():
            output = self.segmentation_model(image_tensor)
            pred_masks = output.cpu().squeeze().numpy()
            
            if len(pred_masks.shape) == 3:
                disc_mask = (pred_masks[0] > 0.5).astype(np.uint8)
                cup_mask = (pred_masks[1] > 0.5).astype(np.uint8)
            else:
                disc_mask = (pred_masks > 0.5).astype(np.uint8)
                cup_mask = np.zeros_like(disc_mask)
            
            # Transform back to original size
            scale, x_offset, y_offset, new_w, new_h = transform_params
            disc_mask_cropped = disc_mask[y_offset:y_offset+new_h, x_offset:x_offset+new_w]
            cup_mask_cropped = cup_mask[y_offset:y_offset+new_h, x_offset:x_offset+new_w]
            
            original_h, original_w = original_shape[:2]
            disc_mask_original = cv2.resize(disc_mask_cropped, (original_w, original_h), 
                                        interpolation=cv2.INTER_NEAREST)
            
            # FIX: Check if mask is horizontal and correct it
            if np.sum(disc_mask_original) > 0:
                contours, _ = cv2.findContours(disc_mask_original, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    largest_contour = max(contours, key=cv2.contourArea)
                    x, y, w, h = cv2.boundingRect(largest_contour)
                    aspect_ratio = w / h
                    
                    print(f"Detected mask aspect ratio: {aspect_ratio:.2f}")
                    
                    # If too horizontal (aspect ratio > 1.5), create a circular mask instead
                    if aspect_ratio > 1.5:
                        print("Fixing horizontal mask - creating circular mask")
                        
                        M = cv2.moments(largest_contour)
                        if M["m00"] > 0:
                            center_x = int(M["m10"] / M["m00"])
                            center_y = int(M["m01"] / M["m00"])
                            
                            area = cv2.contourArea(largest_contour)
                            radius = int(np.sqrt(area / np.pi) * 0.6)
                            
                            disc_mask_original = np.zeros((original_h, original_w), dtype=np.uint8)
                            cv2.circle(disc_mask_original, (center_x, center_y), radius, 1, -1)
                            print(f"Created circular mask at ({center_x}, {center_y}) with radius {radius}")
            
            cup_mask_original = cv2.resize(cup_mask_cropped, (original_w, original_h), 
                                        interpolation=cv2.INTER_NEAREST)
            
            return disc_mask_original, cup_mask_original


    def calculate_avr_ratio_proper(self, fundus_image, av_classification_image, optic_disc_mask, optic_cup_mask=None):
        """Calculate AVR ratio with corrected orientation and draw all concentric circles (guaranteed visible)"""
        print("\n=== Starting AVR Calculation with Orientation Fix ===")
        h, w = fundus_image.shape[:2]
        av_resized = cv2.resize(av_classification_image, (w, h), interpolation=cv2.INTER_NEAREST)
        optic_disc_labels = self.create_corrected_optic_disc_labels(fundus_image, optic_disc_mask)
        if optic_disc_labels is None:
            return 0.7, cv2.cvtColor(fundus_image, cv2.COLOR_RGB2BGR)
        fundus_bgr = cv2.cvtColor(fundus_image, cv2.COLOR_RGB2BGR)
        av_bgr = cv2.cvtColor(av_resized, cv2.COLOR_RGB2BGR)
        b, g, r = cv2.split(av_bgr)
        vein_pixels = np.sum(b > 128)
        artery_pixels = np.sum(r > 128)
        print(f"Total vessel pixels - Veins: {vein_pixels}, Arteries: {artery_pixels}")
        if vein_pixels < 100 or artery_pixels < 100:
            print("Insufficient vessel data detected")
            return 0.7, fundus_bgr
        df_results = pd.DataFrame()
        # --- Draw all concentric circles on a base image ---
        circle_image = fundus_bgr.copy()
        blue_channel = optic_disc_labels[:,:,2]
        moments = cv2.moments(blue_channel)
        if moments["m00"] > 0:
            c_x = int(moments["m10"] / moments["m00"])
            c_y = int(moments["m01"] / moments["m00"])
            disc_area = np.sum(blue_channel > 0)
            base_radius = np.sqrt(disc_area / np.pi)
        else:
            c_x, c_y = w//2, h//2
            base_radius = min(h, w) // 8
        center_coordinates = (c_x, c_y)
        selected_radii = [1.5, 1.8, 2.0, 2.2]
        for radius in selected_radii:
            if radius <= 1.8:
                circle_radius = int(base_radius * radius)
            else:
                circle_radius = int(base_radius * (0.8 + (radius - 1.0) * 0.3))
            min_radius = int(base_radius * 0.8)
            max_radius = int(base_radius * 2.0)
            circle_radius = max(min_radius, min(circle_radius, max_radius))
            max_to_left = c_x
            max_to_right = w - c_x
            max_to_top = c_y
            max_to_bottom = h - c_y
            max_fit_radius = min(max_to_left, max_to_right, max_to_top, max_to_bottom)
            circle_radius = min(circle_radius, max_fit_radius)
            max_allowed_radius = int(0.3 * min(h, w))
            circle_radius = min(circle_radius, max_allowed_radius)
            cv2.circle(circle_image, center_coordinates, circle_radius, (255, 255, 255), 1)
        # --- End concentric circles ---
        # For vessel overlays, always start from a fresh copy of circle_image
        result_image = circle_image.copy()
        for radius in selected_radii:
            try:
                result_image, _df = self.calculate_avr_improved(result_image, optic_disc_labels, av_bgr, "analysis", radius)
                if len(_df) > 0:
                    df_results = pd.concat([df_results, _df])
                    print(f" Added {len(_df)} measurements for radius {radius}")
            except Exception as e:
                print(f" Error processing radius {radius}: {e}")
        if len(df_results) > 0:
            try:
                avr_ratio = self.avr_calculation_improved(df_results, selected_radii)
                print(f" Final AVR ratio: {avr_ratio:.4f}")
            except Exception as e:
                print(f" Error in AVR calculation: {e}")
                avr_ratio = 0.7
        else:
            print(" No valid measurements found")
            avr_ratio = 0.7
        return avr_ratio, result_image

    def create_corrected_optic_disc_labels(self, fundus_image, optic_disc_mask):
        """Create properly sized optic disc labels"""
        h, w = fundus_image.shape[:2]
        
        if np.sum(optic_disc_mask) == 0:
            print("ERROR: Empty optic disc mask!")
            return None
        
        # Find the center and size of the mask
        moments = cv2.moments(optic_disc_mask.astype(np.uint8))
        if moments["m00"] == 0:
            return None
            
        center_x = int(moments["m10"] / moments["m00"])
        center_y = int(moments["m01"] / moments["m00"])
        area = np.sum(optic_disc_mask)
        radius = int(np.sqrt(area / np.pi))
        
        print(f"Optic disc - Center: ({center_x}, {center_y}), Radius: {radius}")
        
        # Create labels
        optic_disc_labels = np.zeros((h, w, 3), dtype=np.uint8)
        
        # Green channel: original mask
        optic_disc_labels[optic_disc_mask == 1, 1] = 255
        
        # Blue channel: clean circular boundary (slightly smaller for better analysis)
        clean_radius = int(radius * 0.9)  # Make it 90% of detected size
        cv2.circle(optic_disc_labels, (center_x, center_y), clean_radius, (0, 0, 255), -1)
        
        print(f"Created clean circular boundary with radius: {clean_radius}")
        
        return optic_disc_labels

    def calculate_avr_improved(self, av_image, od_labels, av_labels, file, radius):
        """Fixed version with correct circle sizing and circle always inside fundus"""
        print(f"\n=== Processing radius {radius} ===")
        
        df = pd.DataFrame()
        
        # Find optic disc center from blue channel
        blue_channel = od_labels[:,:,2]
        moments = cv2.moments(blue_channel)
        
        if moments["m00"] > 0:
            c_x = int(moments["m10"] / moments["m00"])
            c_y = int(moments["m01"] / moments["m00"])
            
            # FIX: Calculate proper base radius
            disc_area = np.sum(blue_channel > 0)
            base_radius = np.sqrt(disc_area / np.pi)
            
            # The radius should be AROUND the optic disc, not much larger
            if radius <= 1.8:
                circle_radius = int(base_radius * radius)
            else:
                circle_radius = int(base_radius * (0.8 + (radius - 1.0) * 0.3))
            min_radius = int(base_radius * 0.8)
            max_radius = int(base_radius * 2.0)
            circle_radius = max(min_radius, min(circle_radius, max_radius))
            # Clamp so circle fits inside fundus
            h, w = av_image.shape[:2]
            max_to_left = c_x
            max_to_right = w - c_x
            max_to_top = c_y
            max_to_bottom = h - c_y
            max_fit_radius = min(max_to_left, max_to_right, max_to_top, max_to_bottom)
            circle_radius = min(circle_radius, max_fit_radius)
            # Final clamp: never exceed 30% of min image dimension
            max_allowed_radius = int(0.3 * min(h, w))
            circle_radius = min(circle_radius, max_allowed_radius)
            print(f" Center: ({c_x}, {c_y})")
            print(f" Base radius: {base_radius:.1f}")
            print(f" Analysis radius (clamped): {circle_radius}")
        else:
            print(" Could not find optic disc center")
            h, w = av_image.shape[:2]
            c_x, c_y = w//2, h//2
            circle_radius = min(50, h//2, w//2)
        center_coordinates = (c_x, c_y)
        # Draw the circle for visualization
        cv2.circle(av_image, center_coordinates, circle_radius, (255, 255, 255), 2)
        
        # Create mask for vessel intersection
        mask = np.zeros(av_labels.shape[:2], dtype=np.uint8)
        cv2.circle(mask, center_coordinates, circle_radius, 255, 3)  # Thicker circle for better intersection
        
        # Process vessels (rest of the code remains the same)
        b, g, r = cv2.split(av_labels)
        
        vein_intersections = np.logical_and(mask > 0, b > 128)
        artery_intersections = np.logical_and(mask > 0, r > 128)
        
        vein_count = np.sum(vein_intersections)
        artery_count = np.sum(artery_intersections)
        
        print(f"Intersections - Veins: {vein_count}, Arteries: {artery_count}")
        
        # Process veins
        if vein_count > 5:
            vein_mask = (b > 128).astype(np.uint8)
            vein_contours, _ = cv2.findContours(vein_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in vein_contours:
                contour_mask = np.zeros(av_labels.shape[:2], dtype=np.uint8)
                cv2.drawContours(contour_mask, [contour], -1, 255, -1)
                
                intersection = np.logical_and(mask > 0, contour_mask > 0)
                if np.sum(intersection) > 3:
                    area = cv2.contourArea(contour)
                    perimeter = cv2.arcLength(contour, True)
                    if perimeter > 0:
                        width = (4 * area) / perimeter
                        cv2.drawContours(av_image, [contour], -1, VEIN_COLOR, 2)
                        
                        df_aux = pd.DataFrame({
                            'file': [file],
                            'category': ['vein'],
                            'radius': [radius],
                            'points': [contour.reshape(-1, 2)],
                            'distance': [width]
                        })
                        df = pd.concat([df, df_aux])
        
        # Process arteries
        if artery_count > 5:
            artery_mask = (r > 128).astype(np.uint8)
            artery_contours, _ = cv2.findContours(artery_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            
            for contour in artery_contours:
                contour_mask = np.zeros(av_labels.shape[:2], dtype=np.uint8)
                cv2.drawContours(contour_mask, [contour], -1, 255, -1)
                
                intersection = np.logical_and(mask > 0, contour_mask > 0)
                if np.sum(intersection) > 3:
                    area = cv2.contourArea(contour)
                    perimeter = cv2.arcLength(contour, True)
                    if perimeter > 0:
                        width = (4 * area) / perimeter
                        cv2.drawContours(av_image, [contour], -1, ARTERY_COLOR, 2)
                        
                        df_aux = pd.DataFrame({
                            'file': [file],
                            'category': ['artery'],
                            'radius': [radius],
                            'points': [contour.reshape(-1, 2)],
                            'distance': [width]
                        })
                        df = pd.concat([df, df_aux])
        
        print(f"Total measurements for radius {radius}: {len(df)}")
        return av_image, df

    def avr_calculation_improved(self, _df, radius):
        """Improved AVR calculation with better handling"""
        if len(_df) == 0:
            print("No measurements available for AVR calculation")
            return 0.7  # Return a reasonable default
        
        print(f"\n=== AVR Calculation ===")
        print(f"Total measurements: {len(_df)}")
        
        # Group by category
        artery_measurements = _df[_df['category'] == 'artery']['distance'].values
        vein_measurements = _df[_df['category'] == 'vein']['distance'].values
        
        print(f"Artery measurements: {len(artery_measurements)} - {artery_measurements}")
        print(f"Vein measurements: {len(vein_measurements)} - {vein_measurements}")
        
        if len(artery_measurements) == 0 or len(vein_measurements) == 0:
            print("Missing artery or vein measurements")
            return 0.7
        
        # Calculate mean widths
        mean_artery_width = np.mean(artery_measurements)
        mean_vein_width = np.mean(vein_measurements)
        
        if mean_vein_width == 0:
            print("Zero vein width detected")
            return 0.7
        
        avr_ratio = mean_artery_width / mean_vein_width
        
        print(f"Mean artery width: {mean_artery_width:.3f}")
        print(f"Mean vein width: {mean_vein_width:.3f}")
        print(f"AVR ratio: {avr_ratio:.3f}")
        
        # Clamp to reasonable range
        avr_ratio = max(0.3, min(1.2, avr_ratio))
        
        return avr_ratio

    def classify_cvd_risk(self, avr_ratio):
        """Classify cardiovascular disease risk based on AVR ratio"""
        if avr_ratio >= 0.7:
            return {
                "risk_level": "Low",
                "severity": "Normal",
                "description": "Normal arteriovenous ratio",
                "recommendation": "Continue regular health monitoring",
                "emoji": ""
            }
        elif avr_ratio >= 0.5:
            return {
                "risk_level": "Moderate",
                "severity": "Mild Risk",
                "description": "Slightly decreased AVR ratio",
                "recommendation": "Monitor blood pressure and consider lifestyle changes",
                "emoji": ""
            }
        else:
            return {
                "risk_level": "High",
                "severity": "High Risk",
                "description": "Significantly decreased AVR ratio",
                "recommendation": "Consult cardiologist immediately for comprehensive evaluation",
                "emoji": "🚨"
            }

    def create_visualization_proper(self, fundus_image, av_image, optic_disc_mask, result_image, avr_ratio, cvd_analysis, result_id):
        """Create visualization exactly like the original Streamlit output"""
        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        
        # Convert result_image from BGR to RGB for display
        result_image_rgb = cv2.cvtColor(result_image, cv2.COLOR_BGR2RGB)
        
        # Create optic disc visualization (overlay on fundus image)
        optic_disc_viz = fundus_image.copy()
        
        # Create colored overlay for optic disc
        disc_overlay = np.zeros_like(fundus_image)
        disc_overlay[optic_disc_mask == 1] = [0, 255, 0]  # Green for optic disc
        
        # Blend with original image
        alpha = 0.4
        optic_disc_viz = cv2.addWeighted(optic_disc_viz, 1-alpha, disc_overlay, alpha, 0)
        
        # Add contour for better visibility
        contours, _ = cv2.findContours(optic_disc_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            cv2.drawContours(optic_disc_viz, [contour], -1, (0, 255, 0), 2)
        
        # Row 1: Input images
        axes[0, 0].imshow(fundus_image)
        axes[0, 0].set_title("Original Fundus Image", fontsize=14, fontweight='bold')
        axes[0, 0].axis('off')
        
        axes[0, 1].imshow(av_image)
        axes[0, 1].set_title("Arteries/Veins Classification", fontsize=14, fontweight='bold')
        axes[0, 1].axis('off')
        
        axes[0, 2].imshow(optic_disc_viz)
        axes[0, 2].set_title("Optic Disc Segmentation", fontsize=14, fontweight='bold')
        axes[0, 2].axis('off')
        
        # Row 2: Analysis results
        axes[1, 0].imshow(result_image_rgb)
        axes[1, 0].set_title("AVR Analysis Result", fontsize=14, fontweight='bold')
        axes[1, 0].axis('off')
        
        # Combined analysis
        combined = fundus_image.copy()
        h, w = fundus_image.shape[:2]
        av_resized_for_viz = cv2.resize(av_image, (w, h), interpolation=cv2.INTER_NEAREST)
        av_bgr = cv2.cvtColor(av_resized_for_viz, cv2.COLOR_RGB2BGR)
        
        # Overlay vessels
        artery_mask = av_bgr[:,:,2] > 128
        vein_mask = av_bgr[:,:,0] > 128
        combined[artery_mask] = [255, 0, 0]  # Red for arteries
        combined[vein_mask] = [0, 0, 255]    # Blue for veins
        
        # Overlay optic disc boundary
        combined[optic_disc_mask == 1] = [0, 255, 0]  # Green for optic disc boundary
        
        axes[1, 1].imshow(combined)
        axes[1, 1].set_title("Vessels + Optic Disc Analysis", fontsize=14, fontweight='bold')
        axes[1, 1].axis('off')
        
        # Analysis Report
        axes[1, 2].text(0.05, 0.95, f"CVD Risk: {cvd_analysis['risk_level']}", 
                        fontsize=16, fontweight='bold', transform=axes[1, 2].transAxes, color='darkred')
        axes[1, 2].text(0.05, 0.85, f"Severity: {cvd_analysis['severity']}", 
                        fontsize=14, fontweight='bold', transform=axes[1, 2].transAxes, color='red')
        axes[1, 2].text(0.05, 0.75, f"Risk Level: {cvd_analysis['risk_level']}", 
                        fontsize=14, fontweight='bold', transform=axes[1, 2].transAxes, color='orange')
        
        axes[1, 2].text(0.05, 0.65, f"AVR Ratio: {avr_ratio:.4f}", 
                        fontsize=14, fontweight='bold', transform=axes[1, 2].transAxes)
        
        # Calculate and display disc area
        optic_disc_area = np.sum(optic_disc_mask)
        axes[1, 2].text(0.05, 0.55, f"Disc Area: {optic_disc_area} pixels", 
                        fontsize=12, transform=axes[1, 2].transAxes)
        
        axes[1, 2].text(0.05, 0.45, "Recommendation:", fontsize=12, fontweight='bold',
                        transform=axes[1, 2].transAxes)
        axes[1, 2].text(0.05, 0.35, f"{cvd_analysis['recommendation']}", fontsize=10,
                        transform=axes[1, 2].transAxes, wrap=True)
        
        axes[1, 2].text(0.05, 0.15, f"Description: {cvd_analysis['description']}", fontsize=10,
                        transform=axes[1, 2].transAxes, wrap=True)
        
        axes[1, 2].set_title("CVD Risk Analysis Report", fontsize=14, fontweight='bold')
        axes[1, 2].axis('off')
        axes[1, 2].set_xlim(0, 1)
        axes[1, 2].set_ylim(0, 1)
        
        plt.tight_layout()
        
        # Save visualization
        visualization_path = os.path.join(app.config['STATIC_FOLDER'], f"avr_analysis_{result_id}.png")
        fig.savefig(visualization_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        return f"static/avr_analysis_{result_id}.png"

# ResNet-UNet Model for Optic Disc and Cup Segmentation
class ResNetUNet(nn.Module):
    def __init__(self, num_classes=2):
        super(ResNetUNet, self).__init__()
        base_model = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
        self.base_layers = list(base_model.children())

        self.encoder = nn.Sequential(*self.base_layers[:6])
        self.middle = nn.Sequential(*self.base_layers[6:8])

        self.up1 = self.upsample_block(512, 256)
        self.up2 = self.upsample_block(256, 128)
        self.up3 = self.upsample_block(128, 64)
        self.up4 = self.upsample_block(64, 32)

        self.final_conv = nn.Conv2d(32, num_classes, kernel_size=1)

    def upsample_block(self, in_channels, out_channels):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True),
        )

    def forward(self, x):
        enc_out = self.encoder(x)
        middle_out = self.middle(enc_out)

        up1 = self.up1(middle_out)
        up2 = self.up2(up1)
        up3 = self.up3(up2)
        up4 = self.up4(up3)

        output = self.final_conv(up4)
        output = F.interpolate(output, size=(256, 256), mode="bilinear", align_corners=True)
        return torch.sigmoid(output)

MODEL_PATH = "resnet_unet_optic_disc_cup_fixed.pth"
avr_analyzer = AVRAnalysis(model_path=MODEL_PATH)

# Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form['username']
        password = request.form['password']
        
        conn = sqlite3.connect('medical_app.db')
        cursor = conn.cursor()
        cursor.execute('SELECT id, password_hash FROM users WHERE username = ?', (username,))
        user = cursor.fetchone()
        conn.close()
        
        if user and check_password_hash(user[1], password):
            session['user_id'] = user[0]
            session['username'] = username
            return redirect(url_for('dashboard'))
        else:
            flash('Invalid username or password')
    
    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form['username']
        email = request.form['email']
        password = request.form['password']
        
        password_hash = generate_password_hash(password)
        
        try:
            conn = sqlite3.connect('medical_app.db')
            cursor = conn.cursor()
            cursor.execute('INSERT INTO users (username, email, password_hash) VALUES (?, ?, ?)',
                         (username, email, password_hash))
            conn.commit()
            conn.close()
            flash('Account created successfully! Please login.')
            return redirect(url_for('login'))
        except sqlite3.IntegrityError:
            flash('Username or email already exists')
    
    return render_template('signup.html')

@app.route('/dashboard')
def dashboard():
    if 'user_id' not in session:
        return redirect(url_for('login'))
    return render_template('dashboard.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('index'))

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'user_id' not in session:
        return jsonify({'error': 'Please login first'}), 401
    
    try:
        # Get uploaded files
        fundus_file = request.files.get('fundus_image')
        av_file = request.files.get('av_classification')
        
        if not fundus_file or not av_file:
            return jsonify({'error': 'Please upload both fundus image and A/V classification'}), 400
        
        # Save uploaded files
        fundus_filename = secure_filename(fundus_file.filename)
        av_filename = secure_filename(av_file.filename)
        
        fundus_path = os.path.join(app.config['UPLOAD_FOLDER'], fundus_filename)
        av_path = os.path.join(app.config['UPLOAD_FOLDER'], av_filename)
        
        fundus_file.save(fundus_path)
        av_file.save(av_path)
        
        # Load images
        fundus_image = np.array(Image.open(fundus_path).convert('RGB'))
        av_image = np.array(Image.open(av_path).convert('RGB'))
        
        print(f"Original image shapes - Fundus: {fundus_image.shape}, AV: {av_image.shape}")
        
        # Generate optic disc segmentation using our model with proper resizing
        image_tensor, transform_params = avr_analyzer.preprocess_image(fundus_image)
        optic_disc_mask, optic_cup_mask = avr_analyzer.predict_optic_disc(
            image_tensor, fundus_image.shape, transform_params
        )
        
        print(f"Segmentation mask shapes - Disc: {optic_disc_mask.shape}, Cup: {optic_cup_mask.shape}")
        print(f"Disc mask unique values: {np.unique(optic_disc_mask)}")
        print(f"Cup mask unique values: {np.unique(optic_cup_mask)}")
        
        # Check if we have valid segmentation
        if np.sum(optic_disc_mask) == 0:
            print("Warning: No optic disc detected!")
            # Create a dummy circular mask in the center as fallback
            h, w = fundus_image.shape[:2]
            center_y, center_x = h//2, w//2
            radius = min(h, w) // 8
            y, x = np.ogrid[:h, :w]
            mask = (x - center_x)**2 + (y - center_y)**2 <= radius**2
            optic_disc_mask = mask.astype(np.uint8)
            print(f"Created fallback disc mask with {np.sum(optic_disc_mask)} pixels")
        
        # Calculate AVR ratio using the proper method from avr.py
        avr_ratio, result_image = avr_analyzer.calculate_avr_ratio_proper(
            fundus_image, av_image, optic_disc_mask, optic_cup_mask
        )
        
        # Classify CVD risk
        cvd_analysis = avr_analyzer.classify_cvd_risk(avr_ratio)
        
        # Create visualization
        result_id = str(uuid.uuid4())
        visualization_path = avr_analyzer.create_visualization_proper(
            fundus_image, av_image, optic_disc_mask, result_image, avr_ratio, cvd_analysis, result_id
        )
        
        # Save analysis to database
        conn = sqlite3.connect('medical_app.db')
        cursor = conn.cursor()
        cursor.execute('''
            INSERT INTO analyses (user_id, analysis_id, filename, avr_ratio, cvd_risk)
            VALUES (?, ?, ?, ?, ?)
        ''', (session['user_id'], result_id, fundus_filename, avr_ratio, cvd_analysis['risk_level']))
        conn.commit()
        conn.close()
        
        # Clean up uploaded files
        os.remove(fundus_path)
        os.remove(av_path)
        
        return jsonify({
            'success': True,
            'analysis_id': result_id,
            'avr_ratio': round(avr_ratio, 4),
            'cvd_analysis': cvd_analysis,
            'visualization_path': visualization_path
        })
        
    except Exception as e:
        print(f"Analysis error: {str(e)}")
        import traceback
        traceback.print_exc()
        return jsonify({'error': f'Analysis failed: {str(e)}'}), 500

@app.route('/download_report/<analysis_id>')
def download_report(analysis_id):
    if 'user_id' not in session:
        return redirect(url_for('login'))
    
    try:
        # Get analysis data
        conn = sqlite3.connect('medical_app.db')
        cursor = conn.cursor()
        cursor.execute('''
            SELECT filename, avr_ratio, cvd_risk, analysis_date
            FROM analyses 
            WHERE analysis_id = ? AND user_id = ?
        ''', (analysis_id, session['user_id']))
        analysis_data = cursor.fetchone()
        conn.close()
        
        if not analysis_data:
            return "Analysis not found", 404
        
        # Create PDF report
        report_path = f"reports/report_{analysis_id}.pdf"
        doc = SimpleDocTemplate(report_path, pagesize=letter)
        styles = getSampleStyleSheet()
        story = []
        
        # Title
        title_style = ParagraphStyle(
            'CustomTitle',
            parent=styles['Heading1'],
            fontSize=24,
            textColor=colors.darkblue,
            alignment=1
        )
        story.append(Paragraph("CVD Risk Analysis Report", title_style))
        story.append(Spacer(1, 20))
        
        # Patient info
        story.append(Paragraph(f"<b>Analysis ID:</b> {analysis_id}", styles['Normal']))
        story.append(Paragraph(f"<b>Filename:</b> {analysis_data[0]}", styles['Normal']))
        story.append(Paragraph(f"<b>Analysis Date:</b> {analysis_data[3]}", styles['Normal']))
        story.append(Spacer(1, 20))
        
        # Results
        story.append(Paragraph(f"<b>AVR Ratio:</b> {analysis_data[1]:.4f}", styles['Normal']))
        story.append(Paragraph(f"<b>CVD Risk Level:</b> {analysis_data[2]}", styles['Normal']))
        story.append(Spacer(1, 20))
        
        # Add visualization if exists
        viz_path = f"static/avr_analysis_{analysis_id}.png"
        if os.path.exists(viz_path):
            story.append(Paragraph("<b>Analysis Visualization:</b>", styles['Normal']))
            story.append(Spacer(1, 10))
            story.append(ReportImage(viz_path, width=6*inch, height=4*inch))
        
        doc.build(story)
        
        return send_file(report_path, as_attachment=True)
        
    except Exception as e:
        return f"Error generating report: {str(e)}", 500

if __name__ == '__main__':
    init_db()
    app.run(debug=True)