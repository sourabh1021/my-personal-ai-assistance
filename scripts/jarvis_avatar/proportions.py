"""Create and sculpt the MPFB2 male human anatomy, rig, eyes, teeth, tongue, and brows."""

import os
from typing import Any

import bpy
from bl_ext.blender_org.mpfb.services.humanservice import HumanService
from bl_ext.blender_org.mpfb.services.locationservice import LocationService
from bl_ext.blender_org.mpfb.services.targetservice import TargetService

# Anatomical adjustments tuned to match close.png, main.png, left.png, right.png proportions
SCULPT_TARGETS: list[tuple[str, float]] = [
    # Skull & jawline: balanced athletic oval-rectangular jaw, clean chin height
    ("head/head-rectangular.target.gz", 0.35),
    ("head/head-oval.target.gz", 0.25),
    ("head/head-scale-vert-incr.target.gz", 0.08),
    ("chin/chin-bones-incr.target.gz", 0.35),
    ("chin/chin-height-incr.target.gz", 0.16),
    ("chin/chin-width-decr.target.gz", 0.12),
    ("chin/chin-prominent-incr.target.gz", 0.14),
    ("chin/chin-jaw-drop-decr.target.gz", 0.18),
    # Cheekbones & midface
    ("cheek/l-cheek-bones-incr.target.gz", 0.22),
    ("cheek/r-cheek-bones-incr.target.gz", 0.22),
    ("cheek/l-cheek-volume-decr.target.gz", 0.12),
    ("cheek/r-cheek-volume-decr.target.gz", 0.12),
    # Forehead & brow ridge (calm, confident horizontal brow line matching close.png)
    ("forehead/forehead-temple-decr.target.gz", 0.08),
    ("eyebrows/eyebrows-trans-down.target.gz", 0.10),
    ("eyebrows/eyebrows-angle-down.target.gz", 0.03),
    # Eyes: natural male depth, slight upper lid fold
    ("eyes/l-eye-scale-decr.target.gz", 0.08),
    ("eyes/r-eye-scale-decr.target.gz", 0.08),
    ("eyes/l-eye-eyefold-down.target.gz", 0.16),
    ("eyes/r-eye-eyefold-down.target.gz", 0.16),
    ("eyes/l-eye-push1-in.target.gz", 0.12),
    ("eyes/r-eye-push1-in.target.gz", 0.12),
    # Nose: straight refined bridge & nostrils matching close.png
    ("nose/nose-hump-decr.target.gz", 0.22),
    ("nose/nose-width1-decr.target.gz", 0.20),
    ("nose/nose-width2-decr.target.gz", 0.22),
    ("nose/nose-point-width-decr.target.gz", 0.24),
    ("nose/nose-scale-depth-incr.target.gz", 0.12),
    ("nose/nose-nostrils-width-decr.target.gz", 0.22),
    # Mouth: balanced natural male lips & width
    ("mouth/mouth-scale-horiz-incr.target.gz", 0.14),
    ("mouth/mouth-upperlip-volume-incr.target.gz", 0.06),
    ("mouth/mouth-lowerlip-volume-incr.target.gz", 0.06),
    # Athletic V-taper shoulders & slim waist matching main.png
    ("torso/torso-vshape-incr.target.gz", 0.30),
    ("torso/measure-shoulder-dist-incr.target.gz", 0.22),
    ("torso/measure-waist-circ-decr.target.gz", 0.18),
    ("torso/torso-muscle-pectoral-incr.target.gz", 0.16),
]


def _darken_hair_strip_material(obj: bpy.types.Object, value: float = 0.08) -> None:
    for slot in obj.material_slots:
        mat = slot.material
        if not mat or not mat.use_nodes:
            continue
        if hasattr(mat, "blend_method"):
            mat.blend_method = "CLIP"
        if hasattr(mat, "alpha_threshold"):
            mat.alpha_threshold = 0.35
        for node in mat.node_tree.nodes:
            if node.type == "BSDF_PRINCIPLED":
                hue_node = mat.node_tree.nodes.new("ShaderNodeHueSaturation")
                hue_node.inputs["Value"].default_value = value
                hue_node.inputs["Saturation"].default_value = 0.25
                base_input = node.inputs["Base Color"]
                if base_input.links:
                    from_sock = base_input.links[0].from_socket
                    mat.node_tree.links.new(from_sock, hue_node.inputs["Color"])
                    mat.node_tree.links.new(hue_node.outputs["Color"], base_input)
                else:
                    base_input.default_value = (0.025, 0.022, 0.021, 1.0)
                node.inputs["Roughness"].default_value = 0.72


def _tune_anatomy_materials(
    eyes_obj: bpy.types.Object,
    teeth_obj: bpy.types.Object,
    tongue_obj: bpy.types.Object,
) -> None:
    if eyes_obj:
        for slot in eyes_obj.material_slots:
            mat = slot.material
            if mat and mat.use_nodes:
                for node in mat.node_tree.nodes:
                    if node.type == "BSDF_PRINCIPLED":
                        node.inputs["Roughness"].default_value = 0.06
                        if "IOR" in node.inputs:
                            node.inputs["IOR"].default_value = 1.42
    if teeth_obj:
        for slot in teeth_obj.material_slots:
            mat = slot.material
            if mat and mat.use_nodes:
                for node in mat.node_tree.nodes:
                    if node.type == "BSDF_PRINCIPLED":
                        node.inputs["Roughness"].default_value = 0.22
    if tongue_obj:
        for slot in tongue_obj.material_slots:
            mat = slot.material
            if mat and mat.use_nodes:
                for node in mat.node_tree.nodes:
                    if node.type == "BSDF_PRINCIPLED":
                        node.inputs["Roughness"].default_value = 0.45


def create_jarvis_base_human() -> dict[str, Any]:
    """Create the sculpted MPFB2 human, humanoid rig, eyes, teeth, tongue, and brows."""
    macro = TargetService.get_default_macro_info_dict()
    macro["gender"] = 1.0
    macro["age"] = 0.44
    macro["muscle"] = 0.56
    macro["weight"] = 0.43
    macro["height"] = 0.60
    macro["proportions"] = 0.50
    macro["caucasian"] = 0.72
    macro["asian"] = 0.16
    macro["african"] = 0.12

    basemesh = HumanService.create_human(
        mask_helpers=True,
        detailed_helpers=True,
        extra_vertex_groups=True,
        feet_on_ground=True,
        scale=0.1,
        macro_detail_dict=macro,
    )
    basemesh.name = "JarvisBody"

    sys_targets = LocationService.get_mpfb_data("targets")
    for rel_path, weight in SCULPT_TARGETS:
        full_path = os.path.join(sys_targets, rel_path)
        if weight != 0.0 and os.path.exists(full_path):
            TargetService.load_target(basemesh, full_path, weight=weight)

    TargetService.bake_targets(basemesh)

    # Re-seat feet flush on Z = 0 after sculpting targets
    min_z = min(v.co.z for v in basemesh.data.vertices)
    if abs(min_z) > 1e-4:
        for v in basemesh.data.vertices:
            v.co.z -= min_z
        basemesh.data.update()

    # Apply base light-bronze skin material (enhanced later with face_texture.py)
    user_data = LocationService.get_user_data()
    skin_mhmat = os.path.join(
        user_data,
        "skins",
        "toigo_light_skin_male_bronze",
        "toigo_light_skin_male_bronze.mhmat",
    )
    HumanService.set_character_skin(
        skin_mhmat,
        basemesh,
        skin_type="MAKESKIN",
        material_instances=False,
    )

    # Attach 163-bone humanoid rig (includes jaw, tongue00-07, eyes, spine, 5-finger hands, toes)
    rig = HumanService.add_builtin_rig(basemesh, "default", import_weights=True)
    rig.name = "JarvisArmature"

    eyes = HumanService.add_mhclo_asset(
        os.path.join(user_data, "eyes", "high-poly", "high-poly.mhclo"),
        basemesh,
        asset_type="Eyes",
        subdiv_levels=0,
        material_type="MAKESKIN",
        alternative_materials=os.path.join(user_data, "eyes", "materials", "brown.mhmat"),
    )
    eyes.name = "JarvisEyes"

    teeth = HumanService.add_mhclo_asset(
        os.path.join(user_data, "teeth", "teeth_base", "teeth_base.mhclo"),
        basemesh,
        asset_type="Teeth",
        subdiv_levels=0,
        material_type="MAKESKIN",
    )
    teeth.name = "JarvisTeeth"

    tongue = HumanService.add_mhclo_asset(
        os.path.join(user_data, "tongue", "tongue01", "tongue01.mhclo"),
        basemesh,
        asset_type="Tongue",
        subdiv_levels=0,
        material_type="MAKESKIN",
    )
    tongue.name = "JarvisTongue"

    eyebrows = HumanService.add_mhclo_asset(
        os.path.join(user_data, "eyebrows", "eyebrow008", "eyebrow008.mhclo"),
        basemesh,
        asset_type="Eyebrows",
        subdiv_levels=0,
        material_type="MAKESKIN",
    )
    eyebrows.name = "JarvisEyebrows"
    _darken_hair_strip_material(eyebrows, value=0.10)

    eyelashes = HumanService.add_mhclo_asset(
        os.path.join(user_data, "eyelashes", "eyelashes01", "eyelashes01.mhclo"),
        basemesh,
        asset_type="Eyelashes",
        subdiv_levels=0,
        material_type="MAKESKIN",
    )
    eyelashes.name = "JarvisEyelashes"
    _darken_hair_strip_material(eyelashes, value=0.06)

    _tune_anatomy_materials(eyes, teeth, tongue)

    return {
        "basemesh": basemesh,
        "rig": rig,
        "eyes": eyes,
        "teeth": teeth,
        "tongue": tongue,
        "eyebrows": eyebrows,
        "eyelashes": eyelashes,
    }
