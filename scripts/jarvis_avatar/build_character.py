"""Orchestrate Stage B build: MPFB2 human, face, outfit, rig, .blend, .glb, and renders."""

import json
import os
import sys

import bpy
from mathutils import Vector

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from face_texture import apply_jarvis_face_and_skin_texture  # noqa: E402
from facial_rig import apply_jarvis_facial_rig  # noqa: E402
from outfit_and_hair import build_jarvis_outfit_and_hair, mask_covered_body_faces  # noqa: E402
from proportions import create_jarvis_base_human  # noqa: E402

REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
REF_CLOSE_PATH = os.path.join(
    REPO_ROOT, "frontend", "public", "models", "jarvis-reference", "close.png"
)
SKIN_BAKED_PATH = os.path.join(REPO_ROOT, "data", "jarvis_skin_baked.png")
BLEND_OUT_PATH = os.path.join(REPO_ROOT, "data", "jarvis_human_stageB.blend")
GLB_OUT_PATH = os.path.join(REPO_ROOT, "frontend", "public", "models", "jarvis_avatar.glb")
_SCRATCH_BASE = (
    r"C:\Users\intel\.gemini\antigravity\brain\8a257ae6-ed9c-4d01-b635-284f777afe21\scratch"
)
RENDER_DIR = os.path.join(_SCRATCH_BASE, "renders")
VERIFY_JSON_PATH = os.path.join(_SCRATCH_BASE, "stageB_verify.json")


def _add_studio_lights() -> list[bpy.types.Object]:
    created = []
    world = bpy.context.scene.world or bpy.data.worlds.new("StudioWorld")
    bpy.context.scene.world = world
    world.use_nodes = True
    bg = world.node_tree.nodes.get("Background")
    if bg:
        bg.inputs["Color"].default_value = (0.14, 0.16, 0.20, 1.0)
        bg.inputs["Strength"].default_value = 0.85

    light_specs = [
        ("KeyLight", "AREA", (1.6, -2.2, 2.3), 140.0, (1.0, 0.97, 0.94), 1.4),
        ("FillLight", "AREA", (-1.8, -1.8, 1.7), 65.0, (0.82, 0.90, 1.0), 1.8),
        ("RimLight", "AREA", (0.2, 2.1, 2.2), 95.0, (0.45, 0.85, 1.0), 1.2),
    ]
    for name, ltype, loc, energy, color, size in light_specs:
        ldata = bpy.data.lights.new(name, type=ltype)
        ldata.energy = energy
        ldata.color = color
        if hasattr(ldata, "size"):
            ldata.size = size
        lobj = bpy.data.objects.new(name, ldata)
        bpy.context.collection.objects.link(lobj)
        lobj.location = Vector(loc)
        direction = Vector((0.0, 0.0, 1.2)) - lobj.location
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        created.append(lobj)
    return created


def _render_view(
    cam_obj: bpy.types.Object,
    pos: tuple[float, float, float],
    target: tuple[float, float, float],
    out_file: str,
    lens: float = 50.0,
) -> None:
    cam_obj.data.lens = lens
    cam_obj.location = Vector(pos)
    direction = Vector(target) - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.render.filepath = out_file
    bpy.ops.render.render(write_still=True)


def _render_verification_views(
    basemesh: bpy.types.Object,
    teeth: bpy.types.Object,
    tongue: bpy.types.Object,
    eyes: bpy.types.Object,
) -> list[str]:
    os.makedirs(RENDER_DIR, exist_ok=True)
    lights = _add_studio_lights()

    cam_data = bpy.data.cameras.new("VerifyCam")
    cam_obj = bpy.data.objects.new("VerifyCam", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    bpy.context.scene.camera = cam_obj

    scene = bpy.context.scene
    scene.render.engine = "BLENDER_EEVEE"
    scene.render.resolution_x = 768
    scene.render.resolution_y = 768
    scene.render.image_settings.file_format = "PNG"

    ew = [eyes.matrix_world @ v.co for v in eyes.data.vertices]
    face_z = (sum(v.z for v in ew) / max(1, len(ew))) - 0.035

    outputs = []
    specs = [
        ("front.png", (0.0, -3.1, 0.95), (0.0, 0.0, 0.92), 45.0),
        ("left.png", (-3.1, 0.0, 0.95), (0.0, 0.0, 0.92), 45.0),
        ("right.png", (3.1, 0.0, 0.95), (0.0, 0.0, 0.92), 45.0),
        ("back.png", (0.0, 3.1, 0.95), (0.0, 0.0, 0.92), 45.0),
        ("face_close.png", (0.0, -0.58, face_z), (0.0, -0.05, face_z), 65.0),
    ]
    for fn, pos, tgt, lens in specs:
        p = os.path.join(RENDER_DIR, fn)
        _render_view(cam_obj, pos, tgt, p, lens=lens)
        outputs.append(p)

    # Temporarily activate jawOpen + viseme_aa to inspect teeth, tongue, and lips inside mouth
    for obj in (basemesh, teeth, tongue):
        if obj.data.shape_keys:
            kb = obj.data.shape_keys.key_blocks
            if "jawOpen" in kb:
                kb["jawOpen"].value = 0.72
            if "viseme_aa" in kb:
                kb["viseme_aa"].value = 0.45

    open_path = os.path.join(RENDER_DIR, "face_open.png")
    _render_view(
        cam_obj,
        (0.0, -0.52, face_z - 0.02),
        (0.0, -0.06, face_z - 0.025),
        open_path,
        lens=65.0,
    )
    outputs.append(open_path)

    # Cleanup temporary lights and camera, reset morphs
    for obj in (basemesh, teeth, tongue):
        if obj.data.shape_keys:
            for k in obj.data.shape_keys.key_blocks:
                k.value = 0.0
    bpy.data.objects.remove(cam_obj, do_unlink=True)
    for lobj in lights:
        bpy.data.objects.remove(lobj, do_unlink=True)
    return outputs


def _collect_verification(
    parts: dict,
    facial_stats: dict,
    masked_faces: int,
    renders: list[str],
) -> dict:
    basemesh = parts["basemesh"]
    rig = parts["rig"]
    mesh_objs = [o for o in bpy.data.objects if o.type == "MESH"]
    total_verts = sum(len(o.data.vertices) for o in mesh_objs)
    total_polys = sum(len(o.data.polygons) for o in mesh_objs)

    bones = [b.name for b in rig.data.bones]
    finger_bones = [b for b in bones if "finger" in b]
    required_skeleton = [
        "pelvis.L",
        "pelvis.R",
        "spine01",
        "spine03",
        "neck01",
        "head",
        "jaw",
        "tongue01",
        "upperarm01.L",
        "upperarm01.R",
        "upperleg01.L",
        "upperleg01.R",
        "foot.L",
        "foot.R",
    ]
    missing_bones = [b for b in required_skeleton if b not in bones]

    return {
        "blend_path": BLEND_OUT_PATH,
        "glb_path": GLB_OUT_PATH,
        "glb_size_bytes": os.path.getsize(GLB_OUT_PATH) if os.path.exists(GLB_OUT_PATH) else 0,
        "mesh_objects": {
            o.name: {"verts": len(o.data.vertices), "polys": len(o.data.polygons)}
            for o in mesh_objs
        },
        "total_verts": total_verts,
        "total_polys": total_polys,
        "skeleton_bones": len(bones),
        "finger_bones_count": len(finger_bones),
        "missing_required_bones": missing_bones,
        "masked_hidden_body_faces": masked_faces,
        "facial_rig": facial_stats,
        "basemesh_shapekeys_sample": (
            [k.name for k in basemesh.data.shape_keys.key_blocks][:20]
            if basemesh.data.shape_keys
            else []
        ),
        "renders": renders,
    }


def main() -> None:
    bpy.ops.wm.read_factory_settings(use_empty=True)

    parts = create_jarvis_base_human()
    basemesh = parts["basemesh"]
    rig = parts["rig"]
    eyes = parts["eyes"]
    teeth = parts["teeth"]
    tongue = parts["tongue"]
    eyebrows = parts["eyebrows"]
    eyelashes = parts["eyelashes"]

    apply_jarvis_face_and_skin_texture(basemesh, eyes, REF_CLOSE_PATH, SKIN_BAKED_PATH)
    build_jarvis_outfit_and_hair(basemesh, rig)
    facial_stats = apply_jarvis_facial_rig(basemesh, rig, teeth, tongue, eyebrows, eyelashes)
    masked_faces = mask_covered_body_faces(basemesh, rig)

    # Create clean default rest/idle animation clip on rig so animation players always have "Idle"
    action = bpy.data.actions.new("Idle")
    rig.animation_data_create()
    rig.animation_data.action = action
    chest = rig.pose.bones.get("spine03")
    if chest:
        chest.rotation_mode = "XYZ"
        chest.rotation_euler = (0.0, 0.0, 0.0)
        chest.keyframe_insert(data_path="rotation_euler", frame=1)
        chest.rotation_euler = (-0.015, 0.0, 0.0)
        chest.keyframe_insert(data_path="rotation_euler", frame=45)
        chest.rotation_euler = (0.0, 0.0, 0.0)
        chest.keyframe_insert(data_path="rotation_euler", frame=90)

    os.makedirs(os.path.dirname(BLEND_OUT_PATH), exist_ok=True)
    bpy.ops.file.pack_all()
    bpy.ops.wm.save_as_mainfile(filepath=BLEND_OUT_PATH)

    os.makedirs(os.path.dirname(GLB_OUT_PATH), exist_ok=True)
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.export_scene.gltf(
        filepath=GLB_OUT_PATH,
        export_format="GLB",
        export_yup=True,
        export_apply=False,
        export_animations=True,
        export_morph=True,
        export_skins=True,
        export_materials="EXPORT",
    )

    renders = _render_verification_views(basemesh, teeth, tongue, eyes)
    report = _collect_verification(parts, facial_stats, masked_faces, renders)
    with open(VERIFY_JSON_PATH, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)
    print("STAGE_B_BUILD_OK", json.dumps(report))


if __name__ == "__main__":
    main()
