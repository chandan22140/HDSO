"""
Architecture figure for HadamardQuant paper.
Shows side-by-side comparison of TurboQuant (dense random) vs HadamardQuant (structured Hadamard).
"""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

# Create figure with two subplots side by side (taller to avoid clipping)
fig = plt.figure(figsize=(16, 10))

# ============================================================================
# LEFT: TurboQuant Baseline (Dense Random Rotation)
# ============================================================================
ax_left = plt.subplot(1, 2, 1)
ax_left.set_xlim(-0.5, 4.5)
ax_left.set_ylim(-3, 10)
ax_left.axis('off')
ax_left.set_title('TurboQuant: Dense Random Rotation', fontsize=16, fontweight='bold', pad=14)

# Define colors
color_input = '#E8F4F8'
color_rotation = '#FFE8D1'
color_quant = '#D4E8F8'
color_output = '#D1E8D1'

# TurboQuant boxes
y_pos = 9
box_height = 0.8
box_width = 3

# Input
box1_left = FancyBboxPatch((0.25, y_pos - box_height), box_width, box_height,
                           boxstyle="round,pad=0.1", 
                           edgecolor='black', facecolor=color_input, linewidth=2)
ax_left.add_patch(box1_left)
ax_left.text(0.25 + box_width/2, y_pos - box_height/2, r'Input $\mathbf{x} \in \mathbb{R}^d$',
            ha='center', va='center', fontsize=12, fontweight='bold')

# Arrow down
y_pos -= 1.5
arrow1 = FancyArrowPatch((0.25 + box_width/2, y_pos + 1.5 - box_height),
                         (0.25 + box_width/2, y_pos + 0.15),
                         arrowstyle='->', mutation_scale=25, linewidth=2.5, color='black')
ax_left.add_patch(arrow1)

# Dense Random Rotation
box2_left = FancyBboxPatch((0.25, y_pos - box_height), box_width, box_height,
                           boxstyle="round,pad=0.1",
                           edgecolor='black', facecolor=color_rotation, linewidth=2)
ax_left.add_patch(box2_left)
ax_left.text(0.25 + box_width/2, y_pos - box_height/2 - 0.05, r'Dense Random Matrix $\mathbf{R}$',
            ha='center', va='center', fontsize=12, fontweight='bold')
ax_left.text(0.25 + box_width/2, y_pos - box_height/2 - 0.35, r'$\mathbf{R} \in \mathbb{R}^{d \times d}$ from Haar distribution',
            ha='center', va='center', fontsize=10, style='italic', color='#222')

# Arrow down
y_pos -= 1.5
arrow2 = FancyArrowPatch((0.25 + box_width/2, y_pos + 1.5 - box_height),
                         (0.25 + box_width/2, y_pos + 0.15),
                         arrowstyle='->', mutation_scale=25, linewidth=2.5, color='black')
ax_left.add_patch(arrow2)

# Rotated representation
box3_left = FancyBboxPatch((0.25, y_pos - box_height), box_width, box_height,
                           boxstyle="round,pad=0.1",
                           edgecolor='black', facecolor='#F0F0F0', linewidth=2)
ax_left.add_patch(box3_left)
ax_left.text(0.25 + box_width/2, y_pos - box_height/2, r'Rotated: $\mathbf{y} = \mathbf{R}^\top \mathbf{x}$',
            ha='center', va='center', fontsize=12, fontweight='bold')

# Arrow down
y_pos -= 1.5
arrow3 = FancyArrowPatch((0.25 + box_width/2, y_pos + 1.5 - box_height),
                         (0.25 + box_width/2, y_pos + 0.15),
                         arrowstyle='->', mutation_scale=25, linewidth=2.5, color='black')
ax_left.add_patch(arrow3)

# Quantization
box4_left = FancyBboxPatch((0.25, y_pos - box_height), box_width, box_height,
                           boxstyle="round,pad=0.1",
                           edgecolor='black', facecolor=color_quant, linewidth=2)
ax_left.add_patch(box4_left)
ax_left.text(0.25 + box_width/2, y_pos - box_height/2 - 0.05, r'Per-Coordinate Quantization',
            ha='center', va='center', fontsize=12, fontweight='bold')
ax_left.text(0.25 + box_width/2, y_pos - box_height/2 - 0.35, r'Scalar Lloyd-Max: $\hat{\mathbf{y}}_i = Q(y_i)$',
            ha='center', va='center', fontsize=10, style='italic', color='#222')

# Arrow down
y_pos -= 1.5
arrow4 = FancyArrowPatch((0.25 + box_width/2, y_pos + 1.5 - box_height),
                         (0.25 + box_width/2, y_pos + 0.15),
                         arrowstyle='->', mutation_scale=25, linewidth=2.5, color='black')
ax_left.add_patch(arrow4)

# Output
box5_left = FancyBboxPatch((0.25, y_pos - box_height), box_width, box_height,
                           boxstyle="round,pad=0.1",
                           edgecolor='black', facecolor=color_output, linewidth=2)
ax_left.add_patch(box5_left)
ax_left.text(0.25 + box_width/2, y_pos - box_height/2, r'Output $\hat{\mathbf{x}}$',
            ha='center', va='center', fontsize=12, fontweight='bold')

# ============================================================================
# RIGHT: HadamardQuant (Structured Hadamard Rotation)
# ============================================================================
ax_right = plt.subplot(1, 2, 2)
ax_right.set_xlim(-0.5, 4.5)
ax_right.set_ylim(-3, 10)
ax_right.axis('off')
ax_right.set_title('HadamardQuant: Structured Rotation', fontsize=16, fontweight='bold', pad=14)

# HadamardQuant boxes
y_pos = 9

# Input
box1_right = FancyBboxPatch((0.25, y_pos - box_height), box_width, box_height,
                            boxstyle="round,pad=0.1",
                            edgecolor='black', facecolor=color_input, linewidth=2)
ax_right.add_patch(box1_right)
ax_right.text(0.25 + box_width/2, y_pos - box_height/2, r'Input $\mathbf{x} \in \mathbb{R}^d$',
             ha='center', va='center', fontsize=12, fontweight='bold')

# Arrow down
y_pos -= 1.5
arrow1 = FancyArrowPatch((0.25 + box_width/2, y_pos + 1.5 - box_height),
                         (0.25 + box_width/2, y_pos + 0.15),
                         arrowstyle='->', mutation_scale=25, linewidth=2.5, color='black')
ax_right.add_patch(arrow1)

# Input Preconditioning D3
box2_right = FancyBboxPatch((0.25, y_pos - box_height), box_width, box_height,
                            boxstyle="round,pad=0.1",
                            edgecolor='#D946A6', facecolor='#FDE2FF', linewidth=2.5)
ax_right.add_patch(box2_right)
ax_right.text(0.25 + box_width/2, y_pos - box_height/2, r'Preconditioning: $\mathbf{D}_3$',
             ha='center', va='center', fontsize=12, fontweight='bold', color='#D946A6')

# Arrow down
y_pos -= 1.5
arrow2 = FancyArrowPatch((0.25 + box_width/2, y_pos + 1.5 - box_height),
                         (0.25 + box_width/2, y_pos + 0.15),
                         arrowstyle='->', mutation_scale=25, linewidth=2.5, color='black')
ax_right.add_patch(arrow2)

# FWHT H
box3_right = FancyBboxPatch((0.25, y_pos - box_height), box_width, box_height,
                            boxstyle="round,pad=0.1",
                            edgecolor='#2563EB', facecolor='#DBEAFE', linewidth=2.5)
ax_right.add_patch(box3_right)
ax_right.text(0.25 + box_width/2, y_pos - box_height/2 - 0.05, r'Fast Hadamard: $\mathcal{H}_d$',
             ha='center', va='center', fontsize=12, fontweight='bold', color='#2563EB')
ax_right.text(0.25 + box_width/2, y_pos - box_height/2 - 0.35, r'$O(d \log d)$ structured rotation',
             ha='center', va='center', fontsize=10, style='italic', color='#222')

# Arrow down
y_pos -= 1.5
arrow3 = FancyArrowPatch((0.25 + box_width/2, y_pos + 1.5 - box_height),
                         (0.25 + box_width/2, y_pos + 0.15),
                         arrowstyle='->', mutation_scale=25, linewidth=2.5, color='black')
ax_right.add_patch(arrow3)

# Middle preconditioning D2
box4_right = FancyBboxPatch((0.25, y_pos - box_height), box_width, box_height,
                            boxstyle="round,pad=0.1",
                            edgecolor='#D946A6', facecolor='#FDE2FF', linewidth=2.5)
ax_right.add_patch(box4_right)
ax_right.text(0.25 + box_width/2, y_pos - box_height/2, r'Preconditioning: $\mathbf{D}_2$',
             ha='center', va='center', fontsize=12, fontweight='bold', color='#D946A6')

# Arrow down
y_pos -= 1.5
arrow4 = FancyArrowPatch((0.25 + box_width/2, y_pos + 1.5 - box_height),
                         (0.25 + box_width/2, y_pos + 0.15),
                         arrowstyle='->', mutation_scale=25, linewidth=2.5, color='black')
ax_right.add_patch(arrow4)

# FWHT H again
box5_right = FancyBboxPatch((0.25, y_pos - box_height), box_width, box_height,
                            boxstyle="round,pad=0.1",
                            edgecolor='#2563EB', facecolor='#DBEAFE', linewidth=2.5)
ax_right.add_patch(box5_right)
ax_right.text(0.25 + box_width/2, y_pos - box_height/2, r'Fast Hadamard: $\mathcal{H}_d$',
             ha='center', va='center', fontsize=12, fontweight='bold', color='#2563EB')

# Arrow down
y_pos -= 1.5
arrow5 = FancyArrowPatch((0.25 + box_width/2, y_pos + 1.5 - box_height),
                         (0.25 + box_width/2, y_pos + 0.15),
                         arrowstyle='->', mutation_scale=25, linewidth=2.5, color='black')
ax_right.add_patch(arrow5)

# Output preconditioning D1
box6_right = FancyBboxPatch((0.25, y_pos - box_height), box_width, box_height,
                            boxstyle="round,pad=0.1",
                            edgecolor='#D946A6', facecolor='#FDE2FF', linewidth=2.5)
ax_right.add_patch(box6_right)
ax_right.text(0.25 + box_width/2, y_pos - box_height/2, r'Preconditioning: $\mathbf{D}_1$',
             ha='center', va='center', fontsize=12, fontweight='bold', color='#D946A6')

# Arrow down
y_pos -= 1.5
arrow6 = FancyArrowPatch((0.25 + box_width/2, y_pos + 1.5 - box_height),
                         (0.25 + box_width/2, y_pos + 0.15),
                         arrowstyle='->', mutation_scale=25, linewidth=2.5, color='black')
ax_right.add_patch(arrow6)

# Quantization
box7_right = FancyBboxPatch((0.25, y_pos - box_height), box_width, box_height,
                            boxstyle="round,pad=0.1",
                            edgecolor='black', facecolor=color_quant, linewidth=2)
ax_right.add_patch(box7_right)
ax_right.text(0.25 + box_width/2, y_pos - box_height/2 - 0.05, r'Per-Coordinate Quantization',
             ha='center', va='center', fontsize=12, fontweight='bold')
ax_right.text(0.25 + box_width/2, y_pos - box_height/2 - 0.35, r'Scalar Lloyd-Max: $\hat{\mathbf{z}}_i = Q(z_i)$',
             ha='center', va='center', fontsize=10, style='italic', color='#222')

# Arrow down
y_pos -= 1.5
arrow7 = FancyArrowPatch((0.25 + box_width/2, y_pos + 1.5 - box_height),
                         (0.25 + box_width/2, y_pos + 0.15),
                         arrowstyle='->', mutation_scale=25, linewidth=2.5, color='black')
ax_right.add_patch(arrow7)

# Output
box8_right = FancyBboxPatch((0.25, y_pos - box_height), box_width, box_height,
                            boxstyle="round,pad=0.1",
                            edgecolor='black', facecolor=color_output, linewidth=2)
ax_right.add_patch(box8_right)
ax_right.text(0.25 + box_width/2, y_pos - box_height/2, r'Output $\hat{\mathbf{x}}$',
             ha='center', va='center', fontsize=12, fontweight='bold')

# Add structured rotation formula annotation at bottom right (moved slightly up to avoid cropping)
fig.text(0.72, 0.05, r'$\Pi_H = \mathbf{D}_1 \mathcal{H}_d \mathbf{D}_2 \mathcal{H}_d \mathbf{D}_3$',
         fontsize=14, ha='center', bbox=dict(boxstyle='round', facecolor='#E8F8E8', alpha=0.95),
         fontweight='bold')

# Add complexity annotation at bottom left (moved slightly up to avoid cropping)
fig.text(0.28, 0.05, r'Complexity: $O(d^2)$',
         fontsize=12, ha='center', bbox=dict(boxstyle='round', facecolor='#FFE8D1', alpha=0.95),
         fontweight='bold')

# Add note about quantization
fig.text(0.5, 0.96, r'Both pipelines use $b$-bit per-coordinate Lloyd-Max quantization with empirical codebooks',
         fontsize=11, ha='center', style='italic', color='#333')

# Adjust subplot margins and save with extra padding to avoid clipping
plt.subplots_adjust(top=0.90, bottom=0.06, left=0.03, right=0.98)
plt.savefig('c:\\Users\\HP\\Desktop\\Projects\\HDSO\\figures\\architecture.png', dpi=300, bbox_inches='tight', pad_inches=0.30)
plt.savefig('c:\\Users\\HP\\Desktop\\Projects\\HDSO\\figures\\architecture.pdf', format='pdf', bbox_inches='tight', pad_inches=0.30)
print("✓ Architecture figure saved to figures/architecture.png and figures/architecture.pdf")
print("Figure dimensions: 16x10 inches at 300 DPI")
