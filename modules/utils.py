import cv2
import numpy as np
import math

def safe_uint8(value):
    """Safely convert any value to uint8 range"""
    try:
        return np.uint8(max(0, min(255, int(float(value)))))
    except:
        return np.uint8(128)

def safe_color_tuple(color_input):
    """Safely convert any color input to a valid (R, G, B) tuple"""
    try:
        if isinstance(color_input, (list, tuple)) and len(color_input) >= 3:
            return (safe_uint8(color_input[0]), 
                   safe_uint8(color_input[1]), 
                   safe_uint8(color_input[2]))
    except:
        pass
    return (128, 128, 128)  # Default gray

def overlay_image_alpha(img, overlay, x, y):
    h, w = overlay.shape[:2]
    if x < 0: x = 0
    if y < 0: y = 0
    if x + w > img.shape[1]: x = img.shape[1] - w
    if y + h > img.shape[0]: y = img.shape[0] - h
    if overlay.shape[2] < 4:
        overlay = cv2.cvtColor(overlay, cv2.COLOR_BGR2BGRA)
    b, g, r, a = cv2.split(overlay)
    overlay_color = cv2.merge((b, g, r))
    alpha_mask = a / 255.0
    alpha_inv = 1.0 - alpha_mask
    roi = img[y:y+h, x:x+w]
    for c in range(3):
        roi[:, :, c] = (alpha_mask * overlay_color[:, :, c] +
                        alpha_inv * roi[:, :, c])
    img[y:y+h, x:x+w] = roi
    return img

def is_pinch(lmList, threshold=40):
    if len(lmList) < 9: return False
    x1, y1 = lmList[4][1], lmList[4][2]
    x2, y2 = lmList[8][1], lmList[8][2]
    return ((x2 - x1)**2 + (y2 - y1)**2)**0.5 < threshold

def check_bonds(atoms, bond_distance=80):
    bonds = []
    for i, a1 in enumerate(atoms):
        for j, a2 in enumerate(atoms):
            if i >= j: continue
            x1, y1 = a1['center']
            x2, y2 = a2['center']
            if ((x2-x1)**2 + (y2-y1)**2)**0.5 < bond_distance:
                bonds.append((i, j))
    return bonds

def draw_bonds(img, atoms, bonds, thickness=6):
    """Draw prettier bonds with gradient shading between atoms."""
    overlay = img.copy()
    
    for i, j in bonds:
        x1, y1 = atoms[i]['center']
        x2, y2 = atoms[j]['center']
        
        # Get atom colors (fall back to white if missing)
        c1 = atoms[i].get('color', (255, 255, 255))
        c2 = atoms[j].get('color', (255, 255, 255))
        
        # Create gradient bond by interpolating colors along the line
        steps = int(np.hypot(x2 - x1, y2 - y1) / 4)
        for t in np.linspace(0, 1, steps):
            xt = int(x1 * (1 - t) + x2 * t)
            yt = int(y1 * (1 - t) + y2 * t)
            color = (
                int(c1[0] * (1 - t) + c2[0] * t),
                int(c1[1] * (1 - t) + c2[1] * t),
                int(c1[2] * (1 - t) + c2[2] * t)
            )
            cv2.circle(overlay, (xt, yt), thickness // 2, color, -1, cv2.LINE_AA)
    
    # Blend overlay with original for smoothness
    cv2.addWeighted(overlay, 0.8, img, 0.2, 0, img)
    return img


def create_3d_sphere(size, base_color):
    img = np.zeros((size, size, 4), dtype=np.uint8)
    c = size // 2
    r = c - 4
    
    for y in range(size):
        for x in range(size):
            dx, dy = x - c, y - c
            d = (dx*dx + dy*dy) ** 0.5
            
            if d <= r:
                z = (r*r - dx*dx - dy*dy) ** 0.5
                light = max(0.2, (-0.6*dx - 0.6*dy + 1.2*z) / (r * 1.55))
                edge = max(0, min(1, r - d + 1))
                
                rgb = [int(base_color[i] * light) for i in range(3)]
                img[y, x] = [rgb[2], rgb[1], rgb[0], int(255 * edge)]
    
    return img

def add_subtle_glow(img, base_color, glow_radius=8, glow_intensity=0.3):
    """Add a subtle glow effect around the atom"""
    size = img.shape[0]
    glow_img = np.zeros((size, size, 4), dtype=np.uint8)
    center = size // 2
    
    # Ensure base_color is safe
    safe_base = safe_color_tuple(base_color)
    
    for y in range(size):
        for x in range(size):
            dx = x - center
            dy = y - center
            distance = math.sqrt(dx**2 + dy**2)
            
            if distance <= center + glow_radius:
                # Calculate glow intensity with smooth falloff
                glow_factor = max(0, 1.0 - (distance - center) / glow_radius)
                glow_factor = glow_factor ** 2  # Quadratic falloff for smoother glow
                
                if glow_factor > 0:
                    alpha = safe_uint8(100 * glow_factor * glow_intensity)
                    # Use safe_uint8 for all color values
                    glow_img[y, x] = [safe_uint8(safe_base[2]), 
                                     safe_uint8(safe_base[1]), 
                                     safe_uint8(safe_base[0]), 
                                     alpha]
    
    return glow_img

def make_atom_image(element, ELEMENTS, size=64):
    """Create a beautiful 3D atom with glow effects and element symbol"""
    
    # Default color
    base_color = (128, 128, 128)
    
    # Get color from your elements database
    if element in ELEMENTS:
        try:
            color_data = ELEMENTS[element]["color"]
            if isinstance(color_data, (list, tuple)) and len(color_data) >= 3:
                base_color = safe_color_tuple(color_data)
        except:
            pass
    
    # Enhanced color palette for better visuals (fallback)
    element_colors = {
        'H': (255, 240, 245),   # Very light pink
        'He': (217, 255, 255),  # Very light cyan
        'Li': (204, 128, 255),  # Light purple
        'Be': (194, 255, 0),    # Bright lime
        'B': (255, 181, 181),   # Light pink
        'C': (80, 80, 80),      # Dark gray
        'N': (48, 80, 248),     # Blue
        'O': (255, 13, 13),     # Red
        'F': (144, 224, 80),    # Light green
        'Ne': (179, 227, 245),  # Light blue
        'Na': (171, 92, 242),   # Purple
        'Mg': (138, 255, 0),    # Lime
        'Al': (191, 166, 166),  # Silver
        'Si': (240, 200, 160),  # Tan
        'P': (255, 128, 0),     # Orange
        'S': (255, 255, 48),    # Yellow
        'Cl': (31, 240, 31),    # Green
        'Ar': (128, 209, 227),  # Light blue
        'K': (143, 64, 212),    # Violet
        'Ca': (61, 255, 0),     # Bright green
    }
    
    # Use enhanced colors if available and element not in database
    if element not in ELEMENTS and element in element_colors:
        base_color = safe_color_tuple(element_colors[element])
    
    # Create the main 3D sphere
    atom_img = create_3d_sphere(size, base_color)
    
    # Create subtle glow effect
    glow_img = add_subtle_glow(atom_img, base_color, glow_radius=6)
    
    # Combine glow and atom
    final_img = np.zeros((size, size, 4), dtype=np.uint8)
    
    # First blend the glow
    for y in range(size):
        for x in range(size):
            if glow_img[y, x, 3] > 0:
                alpha = float(glow_img[y, x, 3]) / 255.0
                for c in range(3):
                    blended = glow_img[y, x, c] * alpha + final_img[y, x, c] * (1 - alpha)
                    final_img[y, x, c] = safe_uint8(blended)
                final_img[y, x, 3] = max(final_img[y, x, 3], glow_img[y, x, 3])
    
    # Then blend the atom on top
    for y in range(size):
        for x in range(size):
            if atom_img[y, x, 3] > 0:
                alpha = float(atom_img[y, x, 3]) / 255.0
                for c in range(3):
                    blended = atom_img[y, x, c] * alpha + final_img[y, x, c] * (1 - alpha)
                    final_img[y, x, c] = safe_uint8(blended)
                final_img[y, x, 3] = max(final_img[y, x, 3], atom_img[y, x, 3])
    
    # Add element symbol with simple, readable styling
    if element and len(element) <= 2:
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 0.7 if len(element) == 1 else 0.6
        thickness = 2
        
        # Get text dimensions
        (text_width, text_height), _ = cv2.getTextSize(element, font, font_scale, thickness)
        
        # Center the text
        text_x = (size - text_width) // 2
        text_y = (size + text_height) // 2
        
        # Simple approach: Draw black text directly (highly readable on light atoms)
        # or white text on dark atoms
        # Determine if atom is light or dark based on color
        brightness = (base_color[0] + base_color[1] + base_color[2]) / 3
        
        if brightness > 150:  # Light atom - use dark text
            text_color = (0, 0, 0)  # Black
        else:  # Dark atom - use light text
            text_color = (255, 255, 255)  # White
        
        # Draw simple, clean text
        cv2.putText(final_img, element, (text_x, text_y), font, font_scale, text_color, thickness)
    
    return final_img

def evaluate_answer(atoms, bonds, question):
    """Check if built molecule matches expected bonds from question."""
    if "expected_bonds" not in question:
        return False
    built_bonds = []
    for i, j in bonds:
        e1 = atoms[i]['element']
        e2 = atoms[j]['element']
        built_bonds.append(sorted([e1, e2]))
    expected = [sorted(b["between"]) for b in question["expected_bonds"]]
    return sorted(built_bonds) == sorted(expected)