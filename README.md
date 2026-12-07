<img src="https://capsule-render.vercel.app/api?type=waving&color=0:1F3C88,50:2E5899,100:2BB3C0&height=200&section=header&text=Doyoon%20Lee%20(Eli%20Lee)&fontSize=48&fontColor=ffffff&fontAlignY=36&animation=fadeIn" width="100%" alt="Doyoon Lee (Eli Lee)" />

<div align="center">

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=500&size=20&pause=1200&color=4F7CC2&center=true&vCenter=true&width=560&lines=Transcranial+Focused+Ultrasound;Image-Guided+Navigation;Computer+Vision+for+Medicine" alt="Transcranial Focused Ultrasound · Image-Guided Navigation · Computer Vision for Medicine" />

Graduate researcher at the **[Medical Imaging Guided Therapy Lab (MIGT)](https://github.com/MIGT-Lab)**<br>
Department of Biomedical Engineering, **Kyung Hee University**

[![MIGT Lab](https://img.shields.io/badge/Lab-MIGT-1F3C88?style=flat-square&logo=github&logoColor=white)](https://github.com/MIGT-Lab)
[![Website](https://img.shields.io/badge/Website-migt.khu.ac.kr-2E5899?style=flat-square)](https://migt.khu.ac.kr)
[![Email](https://img.shields.io/badge/Email-dlehdbs22%40khu.ac.kr-1F8A96?style=flat-square)](mailto:dlehdbs22@khu.ac.kr)

</div>

---

### 🔬 About

I work on **transcranial focused ultrasound (tFUS)** and **image-guided navigation**,
building simulation and computer-vision tools that help deliver focused ultrasound precisely to targets in the brain.

<table>
<tr>
<td width="50%" align="center"><img src="https://raw.githubusercontent.com/dlehdbs22/dlehdbs22/main/assets/roi_steering.gif" width="100%" alt="3-D ROI filled by focus steering of a hemispherical array" /></td>
<td width="50%" align="center"><img src="https://raw.githubusercontent.com/dlehdbs22/dlehdbs22/main/assets/depth_tracking.gif" width="100%" alt="RGB-D head tracking: depth, face mesh and 6-DoF pose" /></td>
</tr>
<tr>
<td align="center" valign="top"><sub><b>3-D ROI steering</b> · a 256-element hemispherical array steers its focus through 99 planned spots to fill an irregular ROI (91&nbsp;% coverage) · <a href="https://github.com/dlehdbs22/dlehdbs22/blob/main/assets/src/roi_steering_3d.py">source</a></sub></td>
<td align="center" valign="top"><sub><b>Markerless head tracking</b> · synthetic RGB-D head: depth → face mesh &amp; landmarks → 6-DoF pose by rigid registration (~1° error) · <a href="https://github.com/dlehdbs22/dlehdbs22/blob/main/assets/src/depth_head_tracking.py">source</a></sub></td>
</tr>
</table>

| Area | Focus |
|---|---|
| 🧠 **Transcranial focused ultrasound** | Acoustic simulation (k-Wave, hybrid angular spectrum) · phased-array beam steering through the skull |
| 🎯 **Markerless head tracking** | RGB-D and facial-landmark tracking for neuronavigation |
| 🩻 **Medical image registration** | CT–MR registration · patient-to-image alignment |
| 🤖 **Deep learning for medical vision** | Learning-based tracking · 3D scene understanding |

### 🧭 Research Pipeline

```mermaid
flowchart LR
    CT["🩻 CT / MRI<br/>head model"] --> SIM["🌊 Acoustic simulation<br/>HAS · k-Wave"]
    SIM --> STEER["🎯 Skull correction &<br/>3-D ROI steering"]
    STEER --> BENCH["🧪 Water-tank<br/>validation"]
    CAM["📷 RGB-D camera"] --> NAV["🧠 Markerless<br/>head tracking"]
    NAV --> STEER
    SIM -.-> DL["🤖 DL surrogate<br/>fast field prediction"]
    DL -.-> STEER
```

### 🚀 Projects

<table>
<tr>
<td width="33%" valign="top">

**🌊 Transcranial beam steering**

Hemispherical phased-array tFUS, end to end:
acoustic simulation → skull phase-aberration correction → 3-D ROI steering plans → per-element output compensation → water-tank validation.

<sub>Python · MATLAB · HAS · k-Wave · CUDA</sub>

</td>
<td width="33%" valign="top">

**🎯 FaceNAV — markerless neuronavigation**

Tracking the head without fiducial markers:
RGB-D face landmarks → rigid registration to an MRI-derived head model → live pose in 3D Slicer, evaluated against a physics-rendered digital twin.

<sub>MediaPipe · OpenCV · RealSense · 3D Slicer · Isaac Sim</sub>

</td>
<td width="33%" valign="top">

**🧪 Coupling-aware head acoustics**

Full-wave simulation of how the coupling layer between transducer and scalp shapes the transcranial focus, built on CT-derived head models.

<sub>k-Wave · SimpleITK · GPU server</sub>

</td>
</tr>
</table>

### 👁️ Computer Vision — markerless registration

<p align="center">
<img src="https://raw.githubusercontent.com/dlehdbs22/dlehdbs22/main/assets/stereo_icp.gif" width="100%" alt="Active stereo: IR dot projection, SGBM depth, and joint ICP registering a head model to the stereo point cloud" /><br>
<sub><b>Active stereo → joint ICP</b> · an IR projector paints dots on the head, two IR cameras recover depth by semi-global matching, and a head model is registered to the cloud with surface points + facial landmarks — surface-only ICP slides on a smooth head, the landmark term pins rotation · <a href="https://github.com/dlehdbs22/dlehdbs22/blob/main/assets/src/stereo_icp_registration.py">source</a></sub>
</p>

### 🔭 From the Lab Bench

<p align="center">
<img src="https://raw.githubusercontent.com/dlehdbs22/dlehdbs22/main/assets/fields_transcranial.png" width="100%" alt="Focal fields in water and through the skull, fast solver next to full-wave k-Wave" /><br>
<sub><b>Through the skull</b> · the same array and delays, in water and through the skull — fast hybrid angular-spectrum solver (HAS) next to full-wave k-Wave</sub>
</p>

<p align="center">
<img src="https://raw.githubusercontent.com/dlehdbs22/dlehdbs22/main/assets/fields_roi_filling.png" width="100%" alt="Time-averaged intensity of sequential foci filling cortical and deep 3-D ROIs" /><br>
<sub><b>3-D ROI filling</b> · a sequence of steered foci paints an irregular target volume — cortical and deep targets, lateral and axial views (white = ROI)</sub>
</p>

<p align="center">
<img src="https://raw.githubusercontent.com/dlehdbs22/dlehdbs22/main/assets/fields_array_drive.png" width="100%" alt="Per-element amplitude and phase of a 128-element array steered off-axis" /><br>
<sub><b>Steering the array</b> · per-element drive amplitude (top) and phase (bottom) of a 128-element bowl as the focus moves off-axis</sub>
</p>

<p align="center">
<img src="https://raw.githubusercontent.com/dlehdbs22/dlehdbs22/main/assets/fields_membrane.png" width="100%" alt="Acoustic pressure and intensity on a coupling membrane over a CT head model" /><br>
<sub><b>Coupling layer</b> · pressure and net intensity on the coupling membrane, and a section through scalp, membrane and geometric rays</sub>
</p>

<p align="center">
<img src="https://raw.githubusercontent.com/dlehdbs22/dlehdbs22/main/assets/fields_membrane_entry.png" width="100%" alt="Beam intensity entering the scalp for six transducer placements" /><br>
<sub><b>Where the beam enters</b> · intensity crossing the scalp for six placements — dashed = geometric beam footprint, cyan = edge of the coupled area</sub>
</p>

> 🔒 Project code lives in private repositories. The animations are reproducible from the open scripts in [`assets/src`](https://github.com/dlehdbs22/dlehdbs22/tree/main/assets/src); field images are cropped from intermediate simulation outputs, without patient images or identifiers.

### 🛠️ Tech Stack

<div align="center">

**Core**<br>
<img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
<img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch" />
<img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy" />
<img src="https://img.shields.io/badge/MATLAB-0076A8?style=for-the-badge" alt="MATLAB" />
<img src="https://img.shields.io/badge/Linux-FCC624?style=for-the-badge&logo=linux&logoColor=black" alt="Linux" />

**Simulation & Imaging**<br>
<img src="https://img.shields.io/badge/k--Wave-555555?style=for-the-badge" alt="k-Wave" />
<img src="https://img.shields.io/badge/3D_Slicer-1F4E79?style=for-the-badge" alt="3D Slicer" />
<img src="https://img.shields.io/badge/SimpleITK-3C6E9F?style=for-the-badge" alt="SimpleITK" />
<img src="https://img.shields.io/badge/CUDA-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="CUDA" />
<img src="https://img.shields.io/badge/Isaac_Sim-76B900?style=for-the-badge&logo=nvidia&logoColor=white" alt="NVIDIA Isaac Sim" />

**Vision & Sensing**<br>
<img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV" />
<img src="https://img.shields.io/badge/MediaPipe-0097A7?style=for-the-badge&logo=mediapipe&logoColor=white" alt="MediaPipe" />
<img src="https://img.shields.io/badge/Intel_RealSense-0071C5?style=for-the-badge&logo=intel&logoColor=white" alt="Intel RealSense" />

</div>

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:2BB3C0,50:2E5899,100:1F3C88&height=120&section=footer" width="100%" alt="" />
