"""Load ARKit 52 + 15 Viseme shape keys and sync teeth, tongue, eyebrows, and eyelashes."""

import math
import os
from typing import Any

import bpy
from bl_ext.blender_org.mpfb.services.locationservice import LocationService
from bl_ext.blender_org.mpfb.services.targetservice import TargetService
from mathutils import Euler, Vector
from mathutils.kdtree import KDTree

REQUIRED_VISEMES = [
    "viseme_sil",
    "viseme_PP",
    "viseme_FF",
    "viseme_TH",
    "viseme_DD",
    "viseme_kk",
    "viseme_CH",
    "viseme_SS",
    "viseme_nn",
    "viseme_RR",
    "viseme_aa",
    "viseme_E",
    "viseme_I",
    "viseme_O",
    "viseme_U",
]

# Additional aliases expected by existing LipSync.tsx
VISEME_ALIASES = {
    "viseme_ih": "viseme_I",
    "viseme_oh": "viseme_O",
    "viseme_ou": "viseme_U",
}

EYE_BROW_SHAPES = [
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "eyeWideLeft",
    "eyeWideRight",
    "eyeSquintLeft",
    "eyeSquintRight",
]


def _copy_shapekey(obj: bpy.types.Object, src_name: str, dst_name: str, scale: float = 1.0) -> None:
    if not obj.data.shape_keys:
        return
    blocks = obj.data.shape_keys.key_blocks
    if dst_name in blocks or src_name not in blocks:
        return
    basis = blocks["Basis"]
    src = blocks[src_name]
    dst = obj.shape_key_add(name=dst_name, from_mix=False)
    dst.value = 0.0
    for i in range(len(basis.data)):
        delta = src.data[i].co - basis.data[i].co
        dst.data[i].co = basis.data[i].co + delta * scale


def _transfer_kdtree_shapekeys(
    src_obj: bpy.types.Object,
    dst_obj: bpy.types.Object,
    key_names: list[str],
) -> int:
    """Transfer eyebrow & eyelid shape-key offsets cleanly from basemesh via KDTree."""
    if not src_obj.data.shape_keys or not dst_obj:
        return 0
    src_blocks = src_obj.data.shape_keys.key_blocks
    src_basis = src_blocks["Basis"]

    kd = KDTree(len(src_basis.data))
    for i, v in enumerate(src_basis.data):
        kd.insert(v.co, i)
    kd.balance()

    nearest_idx = [kd.find(v.co)[1] for v in dst_obj.data.vertices]
    if not dst_obj.data.shape_keys:
        dst_obj.shape_key_add(name="Basis", from_mix=False)
    dst_basis = dst_obj.data.shape_keys.key_blocks["Basis"]

    added = 0
    for name in key_names:
        if name not in src_blocks or name in dst_obj.data.shape_keys.key_blocks:
            continue
        src_key = src_blocks[name]
        sk = dst_obj.shape_key_add(name=name, from_mix=False)
        sk.value = 0.0
        for vi, src_i in enumerate(nearest_idx):
            delta = src_key.data[src_i].co - src_basis.data[src_i].co
            sk.data[vi].co = dst_basis.data[vi].co + delta
        added += 1
    return added


def _measure_chin_drop(basemesh: bpy.types.Object, key_name: str) -> float:
    """Measure downward Z displacement of the lower chin/lip for a basemesh shape key."""
    if not basemesh.data.shape_keys:
        return 0.0
    blocks = basemesh.data.shape_keys.key_blocks
    if key_name not in blocks:
        return 0.0
    basis = blocks["Basis"]
    sk = blocks[key_name]
    lips_vg = basemesh.vertex_groups.get("lips")
    if lips_vg is None:
        return 0.0
    l_idx = lips_vg.index
    lip_verts = [v.index for v in basemesh.data.vertices if any(g.group == l_idx for g in v.groups)]
    if not lip_verts:
        return 0.0
    mid_z = sum(basis.data[i].co.z for i in lip_verts) / len(lip_verts)
    lower_lips = [i for i in lip_verts if basis.data[i].co.z < mid_z]
    if not lower_lips:
        return 0.0
    dz = sum(sk.data[i].co.z - basis.data[i].co.z for i in lower_lips) / len(lower_lips)
    return max(0.0, -dz)


def _sync_teeth_and_tongue_shapekeys(
    basemesh: bpy.types.Object,
    rig: bpy.types.Object,
    teeth_obj: bpy.types.Object,
    tongue_obj: bpy.types.Object,
) -> list[str]:
    """Create rigid anatomical jaw-pivot shape keys on lower teeth and tongue."""
    jaw_bone = rig.data.bones.get("jaw")
    jaw_pivot = (
        (rig.matrix_world @ jaw_bone.head_local) if jaw_bone else Vector((0.0, -0.055, 1.68))
    )

    # Measure front-most lower teeth distance from jaw pivot for exact radian calibration
    jaw_vg = teeth_obj.vertex_groups.get("jaw")
    jaw_idx = jaw_vg.index if jaw_vg else -1
    lower_weights = {
        v.index: next((g.weight for g in v.groups if g.group == jaw_idx), 0.0)
        for v in teeth_obj.data.vertices
    }
    front_lower_y = min(
        (v.co.y for i, v in enumerate(teeth_obj.data.vertices) if lower_weights.get(i, 0.0) > 0.5),
        default=jaw_pivot.y - 0.06,
    )
    lever_arm = max(0.045, abs(jaw_pivot.y - front_lower_y))

    def _add_jaw_rot_key(
        target_obj: bpy.types.Object,
        name: str,
        angle_x: float,
        yaw_z: float = 0.0,
        slide_y: float = 0.0,
        slide_z: float = 0.0,
        weight_mask_fn=None,
    ) -> None:
        if not target_obj.data.shape_keys:
            target_obj.shape_key_add(name="Basis", from_mix=False)
        if name in target_obj.data.shape_keys.key_blocks:
            return
        basis = target_obj.data.shape_keys.key_blocks["Basis"]
        sk = target_obj.shape_key_add(name=name, from_mix=False)
        sk.value = 0.0
        rot = Euler((angle_x, 0.0, yaw_z), "XYZ").to_matrix()
        shift = Vector((0.0, slide_y, slide_z))
        for i, bco in enumerate(basis.data):
            w = weight_mask_fn(i) if weight_mask_fn else 1.0
            if w <= 0.001:
                sk.data[i].co = bco.co.copy()
            else:
                rotated = jaw_pivot + (rot @ (bco.co - jaw_pivot)) + shift
                sk.data[i].co = bco.co.lerp(rotated, w)

    # Expose upper incisor tips cleanly behind parted lips and seat lower teeth naturally
    for i, v in enumerate(teeth_obj.data.vertices):
        if lower_weights.get(i, 0.0) < 0.5:
            v.co.z -= 0.0048
        else:
            v.co.z -= 0.0015
    teeth_obj.data.update()

    # Compute tongue jaw weights (follow jaw bone + tongue body weights across tongue floor)
    t_jaw_vg = tongue_obj.vertex_groups.get("jaw")
    t_jaw_idx = t_jaw_vg.index if t_jaw_vg else -1
    t_weights = {}
    for v in tongue_obj.data.vertices:
        w = next((g.weight for g in v.groups if g.group == t_jaw_idx), 0.0)
        t_tip_w = max(
            (g.weight for g in v.groups if "tongue" in tongue_obj.vertex_groups[g.group].name),
            default=0.0,
        )
        t_weights[v.index] = max(0.88, max(w, t_tip_w))

    jaw_driven_keys = ["jawOpen", "mouthOpen", *REQUIRED_VISEMES, *VISEME_ALIASES.keys()]
    created_teeth_keys: list[str] = []

    # Calibrated jaw angles (radians around +X jaw condyle pivot -> swings lower teeth DOWN)
    angle_overrides_deg = {
        "jawOpen": 13.5,
        "mouthOpen": 12.0,
        "viseme_aa": 11.5,
        "viseme_O": 9.5,
        "viseme_oh": 9.5,
        "viseme_E": 7.5,
        "viseme_I": 4.5,
        "viseme_ih": 4.5,
        "viseme_U": 5.5,
        "viseme_ou": 5.5,
        "viseme_CH": 4.5,
        "viseme_DD": 5.0,
        "viseme_TH": 4.0,
        "viseme_kk": 5.5,
        "viseme_nn": 4.5,
        "viseme_RR": 4.5,
        "viseme_SS": 2.5,
        "viseme_FF": 2.0,
        "viseme_PP": 0.0,
        "viseme_sil": 0.0,
    }

    for kname in jaw_driven_keys:
        src_key = VISEME_ALIASES.get(kname, kname)
        if src_key == "mouthOpen":
            src_key = "jawOpen"
        drop_m = _measure_chin_drop(basemesh, src_key)
        measured_deg = math.degrees(math.atan2(drop_m * 0.95, lever_arm))
        angle_deg = max(measured_deg, angle_overrides_deg.get(kname, 0.0))
        angle_x = math.radians(min(angle_deg, 18.0))
        _add_jaw_rot_key(
            teeth_obj,
            kname,
            angle_x,
            weight_mask_fn=lambda i: lower_weights.get(i, 0.0),
        )
        # Keep tongue seated cleanly below upper teeth and recessed inside lower arch
        _add_jaw_rot_key(
            tongue_obj,
            kname,
            angle_x * 1.20,
            slide_y=0.0045 * (angle_x / max(0.05, math.radians(14.0))),
            slide_z=-0.0085 * (angle_x / max(0.05, math.radians(14.0))),
            weight_mask_fn=lambda i: t_weights.get(i, 0.0),
        )
        created_teeth_keys.append(kname)

    # Jaw side/forward & tongueOut
    def _lower_mask(i: int) -> float:
        return lower_weights.get(i, 0.0)

    def _tongue_mask(i: int) -> float:
        return t_weights.get(i, 0.0)

    _add_jaw_rot_key(teeth_obj, "jawLeft", 0.0, yaw_z=0.07, weight_mask_fn=_lower_mask)
    _add_jaw_rot_key(teeth_obj, "jawRight", 0.0, yaw_z=-0.07, weight_mask_fn=_lower_mask)
    _add_jaw_rot_key(teeth_obj, "jawForward", 0.0, slide_y=-0.007, weight_mask_fn=_lower_mask)
    _add_jaw_rot_key(tongue_obj, "tongueOut", 0.08, slide_y=-0.018, weight_mask_fn=_tongue_mask)

    return created_teeth_keys


def apply_jarvis_facial_rig(
    basemesh: bpy.types.Object,
    rig: bpy.types.Object,
    teeth_obj: bpy.types.Object,
    tongue_obj: bpy.types.Object,
    eyebrows_obj: bpy.types.Object,
    eyelashes_obj: bpy.types.Object,
) -> dict[str, Any]:
    """Load all 52 ARKit faceunits + 15 visemes and bind secondary facial meshes."""
    user_data = LocationService.get_user_data()
    fu_dir = os.path.join(user_data, "targets", "faceunits")
    vis_dir = os.path.join(user_data, "targets", "visemes")

    faceunits_loaded: list[str] = []
    for fn in sorted(os.listdir(fu_dir)):
        if fn.endswith(".target"):
            sk_name = os.path.splitext(fn)[0]
            TargetService.load_target(basemesh, os.path.join(fu_dir, fn), weight=0.0, name=sk_name)
            faceunits_loaded.append(sk_name)

    visemes_loaded: list[str] = []
    for fn in sorted(os.listdir(vis_dir)):
        if fn.startswith("viseme_") and fn.endswith(".target"):
            sk_name = os.path.splitext(fn)[0]
            TargetService.load_target(basemesh, os.path.join(vis_dir, fn), weight=0.0, name=sk_name)
            visemes_loaded.append(sk_name)

    # Convenience aliases matching LipSync.tsx morph expectations
    _copy_shapekey(basemesh, "jawOpen", "mouthOpen", scale=0.95)
    for alias, src in VISEME_ALIASES.items():
        _copy_shapekey(basemesh, src, alias, scale=1.0)

    # Sync eyebrows, eyelashes, lower teeth, and tongue
    brow_keys = _transfer_kdtree_shapekeys(basemesh, eyebrows_obj, EYE_BROW_SHAPES)
    lash_keys = _transfer_kdtree_shapekeys(basemesh, eyelashes_obj, EYE_BROW_SHAPES)
    teeth_keys = _sync_teeth_and_tongue_shapekeys(basemesh, rig, teeth_obj, tongue_obj)

    # Guarantee every morph starts cleanly at 0.0 resting expression
    for obj in (basemesh, teeth_obj, tongue_obj, eyebrows_obj, eyelashes_obj):
        if obj and obj.data.shape_keys:
            for k in obj.data.shape_keys.key_blocks:
                if k.name != "Basis":
                    k.value = 0.0

    return {
        "faceunits_count": len(faceunits_loaded),
        "visemes_count": len(visemes_loaded),
        "visemes": visemes_loaded,
        "total_basemesh_shapekeys": (
            len(basemesh.data.shape_keys.key_blocks) if basemesh.data.shape_keys else 0
        ),
        "eyebrow_shapekeys": brow_keys,
        "eyelash_shapekeys": lash_keys,
        "teeth_tongue_synced_keys": len(teeth_keys),
    }
