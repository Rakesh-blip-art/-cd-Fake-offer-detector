#!/usr/bin/env python3
"""
Generate simple icons for the browser extension
"""

from PIL import Image, ImageDraw, ImageFont
import os

def create_icon(size, filename):
    """Create a simple icon with the given size"""
    # Create a new image with a red background
    img = Image.new('RGBA', (size, size), (255, 68, 68, 255))
    draw = ImageDraw.Draw(img)
    
    # Add a warning triangle
    triangle_points = [
        (size//2, size//4),
        (size//4, 3*size//4),
        (3*size//4, 3*size//4)
    ]
    draw.polygon(triangle_points, fill=(255, 255, 255, 255))
    
    # Add an exclamation mark
    try:
        font_size = size // 3
        font = ImageFont.truetype("arial.ttf", font_size)
    except:
        font = ImageFont.load_default()
    
    text = "!"
    bbox = draw.textbbox((0, 0), text, font=font)
    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]
    
    x = (size - text_width) // 2
    y = (size - text_height) // 2
    draw.text((x, y), text, fill=(255, 68, 68, 255), font=font)
    
    # Save the image
    img.save(filename, 'PNG')
    print(f"Created {filename}")

def main():
    """Create all required icon sizes"""
    sizes = [16, 32, 48, 128]
    
    for size in sizes:
        filename = f"icon{size}.png"
        create_icon(size, filename)
        print(f"✓ Created {filename}")

if __name__ == "__main__":
    main() 