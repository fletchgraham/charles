# Charles: Technical Implementation Plan

## Executive Summary

This document outlines the technical architecture and implementation strategy for Charles, an AI agent that generates Bargue-style drawing tutorials from reference photographs. The system will analyze images, decompose them into drawable elements, and produce step-by-step charcoal-like renderings with accompanying instructional text.

---

## System Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                        Charles Agent Core                           │
│  ┌─────────────┐  ┌──────────────┐  ┌─────────────────────────────┐│
│  │   Vision    │  │   Drawing    │  │     Tutorial Generation     ││
│  │  Analysis   │──│   Engine     │──│         Pipeline            ││
│  │   Module    │  │   Module     │  │                             ││
│  └─────────────┘  └──────────────┘  └─────────────────────────────┘│
└─────────────────────────────────────────────────────────────────────┘
         │                  │                       │
         ▼                  ▼                       ▼
┌─────────────────┐ ┌───────────────┐ ┌─────────────────────────────┐
│  External APIs  │ │  Rendering    │ │      Output Generation      │
│  - Depth Est.   │ │  - Canvas     │ │  - Step Images              │
│  - Segmentation │ │  - Blender    │ │  - Written Explanations     │
│  - 3D Gen       │ │  - Mark Sim   │ │  - Tutorial JSON            │
│  - VLM          │ │               │ │                             │
└─────────────────┘ └───────────────┘ └─────────────────────────────┘
```

---

## Core Components

### 1. Vision Analysis Module

This module extracts structural information from reference images.

#### 1.1 Subject Isolation & Segmentation

**Recommended: Meta SAM 3 (Segment Anything Model 3)**
- Released November 2025, state-of-the-art zero-shot segmentation
- 848M parameters, supports concept prompts like "statue" or "figure"
- Can segment specific objects without training
- Open source under SAM License

```python
# Conceptual usage
from sam3 import SAM3

model = SAM3.load("sam3-base")
masks = model.segment(image, prompt="classical sculpture bust")
envelope_shape = masks[0].to_polygon()
```

**Alternative: SAM 2** for lighter-weight deployments

Sources:
- [SAM 3 Overview](https://blog.roboflow.com/what-is-sam3/)
- [Meta SAM Announcement](https://about.fb.com/news/2025/11/new-sam-models-detect-objects-create-3d-reconstructions/)

#### 1.2 Depth Estimation

**Primary Recommendation: Depth Anything V2**
- Foundation model for robust monocular depth estimation
- Trained on 62M+ images for excellent generalization
- Handles any image under any circumstances
- Video support available for animated references

**Alternative: Depth Pro (Apple)**
- Zero-shot metric depth estimation
- Produces absolute depth in meters
- 1.8-6x better boundary accuracy than competitors
- Best for when precise depth measurements matter

**Use Case in Charles:**
- Identify depth discontinuities to separate masses
- Determine which forms deserve their own envelope shapes
- Guide the order of drawing (background to foreground)

```python
# Depth analysis for mass separation
from depth_anything_v2 import DepthAnythingV2

depth_model = DepthAnythingV2.load("large")
depth_map = depth_model.predict(reference_image)

# Find significant depth boundaries
mass_boundaries = find_depth_discontinuities(depth_map, threshold=0.15)
```

Sources:
- [Depth Anything V2 GitHub](https://github.com/DepthAnything/Depth-Anything-V2)
- [Roboflow Depth Models Comparison](https://blog.roboflow.com/depth-estimation-models/)

#### 1.3 Light/Shadow Separation

**Approach: Multi-method fusion**

1. **Color Space Conversion** (HSV/LAB)
   - Separate luminance from chrominance
   - Shadow detection via value channel analysis

2. **Threshold-based Separation**
   - Adaptive thresholding on luminance
   - Produces binary light/shadow masks

3. **Deep Learning Enhancement**
   - CNN-based shadow detection for complex scenes
   - Cross-Attentional Dual Decoder Network (CADDN) for fine-grained detection

```python
import cv2
import numpy as np

def separate_light_shadow(image, method='adaptive'):
    # Convert to LAB color space
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l_channel = lab[:,:,0]

    if method == 'adaptive':
        # Adaptive thresholding
        shadow_mask = cv2.adaptiveThreshold(
            l_channel, 255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            blockSize=51, C=10
        )
    elif method == 'otsu':
        # Otsu's method for automatic threshold
        _, shadow_mask = cv2.threshold(
            l_channel, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

    return shadow_mask
```

Sources:
- [Shadow Detection Survey](https://arxiv.org/pdf/1304.1233)
- [Shadow Detection with Deep Learning](https://www.sciencedirect.com/science/article/pii/S0262885624000258)

#### 1.4 Edge & Contour Detection

**OpenCV Canny Edge Detection**
- Industry standard, fast and reliable
- Configurable thresholds for artistic control
- Combined with contour finding for envelope construction

```python
def get_envelope_contours(image, simplification_factor=0.02):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)

    edges = cv2.Canny(blurred, threshold1=50, threshold2=150)
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Simplify to envelope shape
    envelope = max(contours, key=cv2.contourArea)
    epsilon = simplification_factor * cv2.arcLength(envelope, True)
    simplified = cv2.approxPolyDP(envelope, epsilon, True)

    return simplified
```

Sources:
- [OpenCV Canny Tutorial](https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html)
- [Contour Detection with OpenCV](https://learnopencv.com/contour-detection-using-opencv-python-c/)

---

### 2. Drawing Engine Module

This module produces charcoal-like marks on a digital canvas.

#### 2.1 Mark-Making Technology Options

**Option A: p5.brush.js (Recommended for Web/SaaS)**

A sophisticated p5.js extension with built-in charcoal brush simulation.

Pros:
- Pre-built charcoal brush with natural texture
- Vector field integration for stroke direction
- Active development, good documentation
- Perfect for Next.js integration

```javascript
// p5.brush charcoal example
brush.set("charcoal", "#2a2a2a", 15);
brush.strokeField("seabed"); // Natural flow variation
brush.line(x1, y1, x2, y2);
```

Sources:
- [p5.brush GitHub](https://github.com/acamposuribe/p5.brush)
- [p5.brush Documentation](https://p5-brush.cargo.site/)

**Option B: Custom Canvas Rendering**

Build charcoal simulation from scratch for maximum control.

Key techniques:
- **Brush image stamping**: Repeat textured images along stroke paths
- **Bristle simulation**: Multiple offset strokes with varying opacity
- **Pressure sensitivity**: Line width and opacity variation
- **Grain texture overlay**: Paper texture interaction

```javascript
class CharcoalBrush {
  constructor(ctx, grainTexture) {
    this.ctx = ctx;
    this.grain = grainTexture;
    this.bristleCount = 12;
    this.baseOpacity = 0.3;
  }

  stroke(x1, y1, x2, y2, pressure = 0.5) {
    const distance = Math.hypot(x2 - x1, y2 - y1);
    const angle = Math.atan2(y2 - y1, x2 - x1);
    const steps = Math.ceil(distance / 2);

    for (let i = 0; i < steps; i++) {
      const t = i / steps;
      const x = x1 + (x2 - x1) * t;
      const y = y1 + (y2 - y1) * t;

      // Draw multiple bristles with variation
      for (let b = 0; b < this.bristleCount; b++) {
        const offset = (b - this.bristleCount / 2) * pressure * 2;
        const bx = x + Math.cos(angle + Math.PI/2) * offset;
        const by = y + Math.sin(angle + Math.PI/2) * offset;

        this.ctx.globalAlpha = this.baseOpacity * (0.5 + Math.random() * 0.5) * pressure;
        this.ctx.beginPath();
        this.ctx.arc(bx, by, pressure * 3, 0, Math.PI * 2);
        this.ctx.fill();
      }
    }

    // Apply grain texture
    this.applyGrain();
  }
}
```

Sources:
- [Exploring Canvas Drawing Techniques](https://perfectionkills.com/exploring-canvas-drawing-techniques/)
- [Realistic Canvas Paint Tool](https://dev.to/ascorbic/a-more-realistic-html-canvas-paint-tool-313b)

**Option C: Blender Grease Pencil (For High-Fidelity Output)**

Blender's Grease Pencil system offers professional-grade stroke rendering.

Pros:
- Production-quality line art
- Built-in pencil/charcoal materials
- Scriptable via Python (bpy)
- Can render at any resolution

```python
import bpy

def create_charcoal_stroke(points, pressure_values):
    # Create grease pencil object
    gpd = bpy.data.grease_pencils.new("TutorialDrawing")
    gpo = bpy.data.objects.new("Drawing", gpd)
    bpy.context.scene.collection.objects.link(gpo)

    # Create layer and frame
    layer = gpd.layers.new("strokes")
    frame = layer.frames.new(1)

    # Create stroke with charcoal material
    stroke = frame.strokes.new()
    stroke.material_index = 0  # Charcoal material
    stroke.line_width = 40

    stroke.points.add(len(points))
    for i, (point, pressure) in enumerate(zip(points, pressure_values)):
        stroke.points[i].co = (*point, 0)
        stroke.points[i].pressure = pressure
        stroke.points[i].strength = 0.8
```

Sources:
- [Blender Python API](https://docs.blender.org/api/current/index.html)
- [Blenderless Package](https://github.com/oqton/blenderless)

**Recommendation**: Start with **p5.brush.js** for rapid prototyping and web deployment. Graduate to **Blender Grease Pencil** for premium/high-resolution output.

#### 2.2 Mark-Making Primitives

The agent needs access to human-like drawing tools:

| Tool | Description | Implementation |
|------|-------------|----------------|
| `plumb_line` | Vertical reference line | Straight stroke, light opacity |
| `envelope_stroke` | Bold, simplified outline | Connected strokes following polygon |
| `block_in` | Fill area with even tone | Overlapping strokes, consistent direction |
| `hatch` | Parallel lines for tone building | Uniform spacing, angle variation |
| `crosshatch` | Layered hatching | Multiple hatch passes at different angles |
| `blend` | Soften edges/transitions | Reduce contrast, gaussian blur |
| `lift` | Create highlights | Erase or lighten strokes |
| `accent` | Dark emphasis marks | High pressure, concentrated strokes |

---

### 3. 3D Analysis Pipeline (Optional Enhancement)

For complex subjects or when depth estimation alone is insufficient.

#### 3.1 Tripo API Integration

Generate 3D models from reference images for:
- Accurate depth information
- Multiple viewpoint analysis
- Understanding of occluded forms

```python
import requests

def generate_3d_model(image_path):
    """Generate 3D model from reference image using Tripo API"""

    with open(image_path, 'rb') as f:
        response = requests.post(
            'https://api.tripo3d.ai/v2/image-to-3d',
            headers={'Authorization': f'Bearer {TRIPO_API_KEY}'},
            files={'image': f},
            data={'format': 'obj', 'texture': True}
        )

    return response.json()['model_url']
```

Sources:
- [Tripo API Documentation](https://www.tripo3d.ai/api)
- [TripoSR GitHub](https://github.com/VAST-AI-Research/TripoSR)

#### 3.2 Headless Blender Processing

Use Blender for 3D analysis and rendering:

```python
# run_blender_analysis.py
import bpy
import sys

def analyze_model(obj_path):
    # Import 3D model
    bpy.ops.wm.obj_import(filepath=obj_path)
    obj = bpy.context.selected_objects[0]

    # Analyze silhouette from camera angle
    bpy.ops.object.camera_add(location=(0, -5, 1.5))
    camera = bpy.context.object
    camera.rotation_euler = (1.4, 0, 0)

    # Render depth pass
    bpy.context.scene.use_nodes = True
    # ... configure compositor for depth output

    bpy.ops.render.render(write_still=True)

# Run headless
# blender --background --python run_blender_analysis.py -- model.obj
```

Sources:
- [Blender Headless Rendering Guide](https://caretdashcaret.com/2015/05/19/how-to-run-blender-headless-from-the-command-line-without-the-gui/)
- [Blender Tips & Tricks](https://docs.blender.org/api/current/info_tips_and_tricks.html)

---

### 4. AI Reasoning Engine

#### 4.1 Vision-Language Model Integration

Use a VLM (Claude, GPT-4V, or similar) for:
- Artistic decision making
- Written explanations for each step
- Form simplification guidance
- Compositional analysis

**Recommended: Claude Vision (claude-3-5-sonnet or newer)**
- Strong reasoning capabilities
- Excellent at explaining artistic concepts
- Can analyze reference and provide step guidance

```python
import anthropic

client = anthropic.Anthropic()

def analyze_reference_for_drawing(image_base64, current_step):
    response = client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=1024,
        messages=[{
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {
                        "type": "base64",
                        "media_type": "image/jpeg",
                        "data": image_base64
                    }
                },
                {
                    "type": "text",
                    "text": f"""You are an expert atelier drawing instructor analyzing this reference image.

Current step: {current_step}

Provide:
1. What specific forms should be captured at this stage
2. Key simplifications to make
3. What a student should observe
4. Common mistakes to avoid

Focus on classical Bargue-method principles."""
                }
            ]
        }]
    )
    return response.content[0].text
```

Sources:
- [Claude Vision Capabilities](https://www.datastudios.org/post/chatgpt-vs-google-gemini-vs-anthropic-claude-full-report-and-comparison-mid-2025)
- [VLM Guide 2025](https://labelyourdata.com/articles/machine-learning/vision-language-models)

---

## Tutorial Generation Pipeline

### Step-by-Step Workflow

```
┌────────────────────────────────────────────────────────────────────────┐
│                    CHARLES TUTORIAL PIPELINE                           │
├────────────────────────────────────────────────────────────────────────┤
│                                                                        │
│  INPUT: Reference Image                                                │
│     │                                                                  │
│     ▼                                                                  │
│  ┌─────────────────────────────────────────────┐                      │
│  │ STEP 0: Initial Analysis                    │                      │
│  │ - Subject identification (SAM 3)            │                      │
│  │ - Depth map generation (Depth Anything V2)  │                      │
│  │ - Light/shadow separation                   │                      │
│  │ - VLM compositional analysis                │                      │
│  └─────────────────────────────────────────────┘                      │
│     │                                                                  │
│     ▼                                                                  │
│  ┌─────────────────────────────────────────────┐                      │
│  │ STEP 1: Plumb Lines & Measurements          │                      │
│  │ - Identify key vertical alignments          │                      │
│  │ - Mark proportional relationships           │                      │
│  │ OUTPUT: Light construction lines on canvas  │                      │
│  └─────────────────────────────────────────────┘                      │
│     │                                                                  │
│     ▼                                                                  │
│  ┌─────────────────────────────────────────────┐                      │
│  │ STEP 2: Envelope Shape                      │                      │
│  │ - Generate outermost silhouette             │                      │
│  │ - Simplify to 6-12 straight lines           │                      │
│  │ OUTPUT: Geometric envelope on canvas        │                      │
│  └─────────────────────────────────────────────┘                      │
│     │                                                                  │
│     ▼                                                                  │
│  ┌─────────────────────────────────────────────┐                      │
│  │ STEP 3: Mass Separation                     │                      │
│  │ - Use depth map to identify major forms     │                      │
│  │ - Break envelope into sub-envelopes         │                      │
│  │ OUTPUT: Internal mass divisions             │                      │
│  └─────────────────────────────────────────────┘                      │
│     │                                                                  │
│     ▼                                                                  │
│  ┌─────────────────────────────────────────────┐                      │
│  │ STEP 4: Shadow Shape Mapping                │                      │
│  │ - Transfer shadow mask to drawing           │                      │
│  │ - Simplify shadow edges                     │                      │
│  │ OUTPUT: Shadow shape outlines               │                      │
│  └─────────────────────────────────────────────┘                      │
│     │                                                                  │
│     ▼                                                                  │
│  ┌─────────────────────────────────────────────┐                      │
│  │ STEP 5: Shadow Lay-in                       │                      │
│  │ - Fill shadow shapes with even tone         │                      │
│  │ - Use consistent stroke direction           │                      │
│  │ OUTPUT: Blocked-in shadows                  │                      │
│  └─────────────────────────────────────────────┘                      │
│     │                                                                  │
│     ▼                                                                  │
│  ┌─────────────────────────────────────────────┐                      │
│  │ STEP 6: Halftone Development                │                      │
│  │ - Add transitional values                   │                      │
│  │ - Build form through gradation              │                      │
│  │ OUTPUT: Developed tonal range               │                      │
│  └─────────────────────────────────────────────┘                      │
│     │                                                                  │
│     ▼                                                                  │
│  ┌─────────────────────────────────────────────┐                      │
│  │ STEP 7: Edge Refinement & Details           │                      │
│  │ - Sharpen key edges                         │                      │
│  │ - Soften less important transitions         │                      │
│  │ - Add subtle details                        │                      │
│  │ OUTPUT: Finished drawing                    │                      │
│  └─────────────────────────────────────────────┘                      │
│     │                                                                  │
│     ▼                                                                  │
│  OUTPUT: Tutorial JSON + Images + Explanations                        │
│                                                                        │
└────────────────────────────────────────────────────────────────────────┘
```

### Output Format

```json
{
  "tutorial_id": "uuid",
  "reference_image": "url",
  "difficulty": "intermediate",
  "estimated_time": "2-3 hours",
  "steps": [
    {
      "step_number": 1,
      "title": "Establishing Plumb Lines",
      "description": "We begin by identifying the major vertical alignments...",
      "instruction": "Draw a light vertical line through the center of the figure...",
      "reasoning": "Plumb lines help us check our proportions throughout the drawing process...",
      "common_mistakes": ["Drawing lines too dark", "Ignoring subtle tilts"],
      "image_url": "step_1.png",
      "canvas_state": { /* serialized canvas data */ }
    }
    // ... more steps
  ],
  "materials_suggested": ["vine charcoal", "compressed charcoal", "kneaded eraser"],
  "metadata": {
    "generated_at": "timestamp",
    "model_versions": { /* versions of models used */ }
  }
}
```

---

## Technology Stack

### Backend (Agent Core)

| Component | Technology | Purpose |
|-----------|------------|---------|
| Runtime | Python 3.11+ | Core agent logic |
| ML Framework | PyTorch | Model inference |
| Image Processing | OpenCV, PIL | Preprocessing |
| Depth Estimation | Depth Anything V2 | Depth maps |
| Segmentation | SAM 3 | Subject isolation |
| 3D Generation | Tripo API | Optional 3D analysis |
| 3D Processing | Blender (headless) | 3D manipulation |
| VLM | Claude API | Reasoning & explanations |
| Task Queue | Celery + Redis | Async processing |
| Storage | S3-compatible | Image/model storage |

### Frontend (SaaS Platform)

| Component | Technology | Purpose |
|-----------|------------|---------|
| Framework | Next.js 14+ | React framework |
| Styling | Tailwind CSS | UI styling |
| Canvas | p5.js + p5.brush | Drawing display |
| State | Zustand | State management |
| Auth | NextAuth.js | Authentication |
| Database | PostgreSQL | User data |
| Payments | Stripe | Subscriptions |

### Infrastructure

| Component | Technology | Purpose |
|-----------|------------|---------|
| Container | Docker | Deployment |
| Orchestration | Kubernetes | Scaling |
| GPU Compute | Modal / RunPod | ML inference |
| CDN | Cloudflare | Asset delivery |
| Monitoring | Sentry | Error tracking |

---

## Development Phases

### Phase 1: Core Proof of Concept
- [ ] Set up Python project structure
- [ ] Implement subject segmentation with SAM
- [ ] Implement depth estimation with Depth Anything V2
- [ ] Build basic envelope shape extraction
- [ ] Create simple charcoal stroke renderer (canvas or p5)
- [ ] Generate first end-to-end tutorial (static, no VLM reasoning)

### Phase 2: Drawing Engine
- [ ] Implement full charcoal brush simulation
- [ ] Add all mark-making primitives (hatch, crosshatch, blend, lift)
- [ ] Build stroke planning algorithm
- [ ] Implement shadow shape filling
- [ ] Create tonal gradation system

### Phase 3: Agent Intelligence
- [ ] Integrate VLM for artistic decision-making
- [ ] Implement form simplification logic
- [ ] Add written reasoning generation
- [ ] Build step sequencing optimization
- [ ] Create difficulty adjustment system

### Phase 4: 3D Enhancement (Optional)
- [ ] Integrate Tripo API for 3D generation
- [ ] Set up headless Blender pipeline
- [ ] Implement multi-view analysis
- [ ] Add 3D-guided depth refinement

### Phase 5: SaaS Platform
- [ ] Build Next.js frontend
- [ ] Create user authentication
- [ ] Implement upload workflow
- [ ] Build tutorial viewer/player
- [ ] Add progress tracking
- [ ] Integrate payments

### Phase 6: Polish & Scale
- [ ] Optimize inference pipeline
- [ ] Add GPU acceleration
- [ ] Implement caching layer
- [ ] Build tutorial library
- [ ] Add community features

---

## API Design (Draft)

### Generate Tutorial

```
POST /api/v1/tutorials/generate

Request:
{
  "image": "base64 or URL",
  "options": {
    "difficulty": "beginner|intermediate|advanced",
    "steps": 7,
    "include_3d_analysis": false,
    "output_format": "png|svg",
    "resolution": 2048
  }
}

Response:
{
  "tutorial_id": "uuid",
  "status": "processing",
  "estimated_completion": "2024-01-15T10:30:00Z",
  "webhook_url": "optional callback"
}
```

### Get Tutorial

```
GET /api/v1/tutorials/{tutorial_id}

Response:
{
  "tutorial_id": "uuid",
  "status": "complete",
  "steps": [...],
  "download_urls": {
    "full_tutorial": "url",
    "individual_steps": ["url1", "url2", ...]
  }
}
```

---

## Cost Estimates (Per Tutorial)

| Service | Cost | Notes |
|---------|------|-------|
| SAM 3 Inference | ~$0.01 | Self-hosted or API |
| Depth Anything V2 | ~$0.01 | Self-hosted |
| Tripo 3D (optional) | $0.20-0.40 | Per model |
| Claude API | ~$0.05-0.15 | ~1-3K tokens per step |
| GPU Compute | ~$0.10 | Modal/RunPod |
| **Total** | **$0.17-0.67** | Per tutorial |

---

## Risks & Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| Charcoal rendering looks artificial | High | Invest in stroke simulation R&D; consider Blender Grease Pencil |
| Form simplification is inconsistent | Medium | Fine-tune VLM prompts; create reference library |
| Processing time too long | Medium | GPU optimization; async processing; caching |
| Complex subjects fail | Medium | Input validation; difficulty classification |
| API costs exceed projections | Low | Self-host models where possible; implement caching |

---

## Next Steps

1. **Validate core hypothesis**: Can we generate convincing envelope shapes from photos?
2. **Prototype mark-making**: Build charcoal brush that looks hand-drawn
3. **Test depth-to-mass pipeline**: Does depth estimation produce useful mass separations?
4. **VLM integration spike**: How well can Claude guide artistic decisions?

---

## References

### Depth Estimation
- [Depth Anything V2 GitHub](https://github.com/DepthAnything/Depth-Anything-V2)
- [Roboflow Depth Models Guide](https://blog.roboflow.com/depth-estimation-models/)
- [MiDaS GitHub](https://github.com/isl-org/MiDaS)

### Segmentation
- [SAM 3 Announcement](https://about.fb.com/news/2025/11/new-sam-models-detect-objects-create-3d-reconstructions/)
- [SAM 2 Meta AI](https://ai.meta.com/sam2/)
- [Roboflow SAM 3 Overview](https://blog.roboflow.com/what-is-sam3/)

### Mark-Making & Rendering
- [p5.brush Library](https://github.com/acamposuribe/p5.brush)
- [Stroke-Based Rendering (Hertzmann)](https://www.dgp.toronto.edu/~hertzman/sbr02/hertzmann-sbr02.pdf)
- [Canvas Drawing Techniques](https://perfectionkills.com/exploring-canvas-drawing-techniques/)
- [Blender Brushstrokes](https://studio.blender.org/training/stylized-rendering-with-brushstrokes/)

### 3D Generation
- [Tripo API](https://www.tripo3d.ai/api)
- [TripoSR GitHub](https://github.com/VAST-AI-Research/TripoSR)

### Vision-Language Models
- [VLM Comparison 2025](https://qvision.space/blog/gpt-4-vision-vs-gemini-vs-claude-which-multimodal-llm-wins-in-2025)
- [Top Vision Language Models 2025](https://www.datacamp.com/blog/top-vision-language-models)

### Edge Detection & Computer Vision
- [OpenCV Canny Tutorial](https://docs.opencv.org/4.x/da/d22/tutorial_py_canny.html)
- [Contour Detection OpenCV](https://learnopencv.com/contour-detection-using-opencv-python-c/)

### Blender Headless
- [Blender Python API](https://docs.blender.org/api/current/index.html)
- [Blenderless Package](https://github.com/oqton/blenderless)
