"""Project and bake aligned reference facial likeness onto the JARVIS UV skin texture."""

import os
from typing import Any

import bpy
from mathutils import Vector

# Measured pixel coordinates in close.png (1344 x 756, bottom-up image coordinates)
CLOSE_W = 1344.0
CLOSE_H = 756.0
CLOSE_EYE_L_X = 733.0  # viewer right = character left (+X)
CLOSE_EYE_R_X = 612.0  # viewer left = character right (-X)
CLOSE_EYE_Y = 475.0
CLOSE_MOUTH_Y = 345.0
CLOSE_CHIN_Y = 262.0
CLOSE_FOREHEAD_TOP_Y = 602.0


def _compute_face_anchors(
    basemesh: bpy.types.Object, eyes_obj: bpy.types.Object
) -> dict[str, Any]:
    ew = [eyes_obj.matrix_world @ v.co for v in eyes_obj.data.vertices]
    le = [v for v in ew if v.x > 0.0]
    re = [v for v in ew if v.x < 0.0]
    eye_l = sum(le, Vector((0, 0, 0))) / max(1, len(le))
    eye_r = sum(re, Vector((0, 0, 0))) / max(1, len(re))
    eye_mid = (eye_l + eye_r) * 0.5
    eye_dist = max(0.04, abs(eye_l.x - eye_r.x))

    lips_vg = basemesh.vertex_groups.get("lips")
    mouth_z = eye_mid.z - eye_dist * 1.07
    if lips_vg is not None:
        lips_idx = lips_vg.index
        lip_zs = [
            v.co.z
            for v in basemesh.data.vertices
            if any(g.group == lips_idx for g in v.groups)
        ]
        if lip_zs:
            mouth_z = (min(lip_zs) + max(lip_zs)) * 0.5

    # Vertical scale aligns eye line AND mouth seam simultaneously
    px_per_m_x = (CLOSE_EYE_L_X - CLOSE_EYE_R_X) / eye_dist
    dz_mouth = max(0.03, eye_mid.z - mouth_z)
    px_per_m_z = (CLOSE_EYE_Y - CLOSE_MOUTH_Y) / dz_mouth

    face_center_z = eye_mid.z * 0.54 + mouth_z * 0.46
    chin_cut_z = mouth_z - dz_mouth * 0.56
    return {
        "eye_mid": eye_mid,
        "eye_dist": eye_dist,
        "mouth_z": mouth_z,
        "px_per_m_x": px_per_m_x,
        "px_per_m_z": px_per_m_z,
        "face_center_z": face_center_z,
        "chin_cut_z": chin_cut_z,
    }


def _build_projection_bake_material(
    basemesh: bpy.types.Object,
    base_skin_img: bpy.types.Image,
    close_img: bpy.types.Image,
    anchors: dict[str, Any],
) -> bpy.types.Material:
    """Create temporary Cycles shader that blends landmark-aligned close.png onto base skin UV."""
    mat = bpy.data.materials.new("JarvisFaceBakeTemp")
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    # Base UV skin image
    uv_node = nt.nodes.new("ShaderNodeUVMap")
    base_tex = nt.nodes.new("ShaderNodeTexImage")
    base_tex.image = base_skin_img
    nt.links.new(uv_node.outputs["UV"], base_tex.inputs["Vector"])

    # Warm-olive skin balance matching close.png cheeks, forehead, ears, and neck seamlessly
    base_hsv = nt.nodes.new("ShaderNodeHueSaturation")
    base_hsv.inputs["Saturation"].default_value = 0.78
    base_hsv.inputs["Value"].default_value = 0.90
    nt.links.new(base_tex.outputs["Color"], base_hsv.inputs["Color"])

    base_bc = nt.nodes.new("ShaderNodeBrightContrast")
    base_bc.inputs["Bright"].default_value = -0.015
    base_bc.inputs["Contrast"].default_value = 0.03
    nt.links.new(base_hsv.outputs["Color"], base_bc.inputs["Color"])

    # Object coordinates on basemesh (world scale aligned to feet at 0)
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Position"], sep.inputs["Vector"])

    eye_mid: Vector = anchors["eye_mid"]
    px_x: float = anchors["px_per_m_x"]
    px_z: float = anchors["px_per_m_z"]

    # u = 0.5 + x * (px_x / CLOSE_W)
    mul_u = nt.nodes.new("ShaderNodeMath")
    mul_u.operation = "MULTIPLY"
    mul_u.inputs[1].default_value = px_x / CLOSE_W
    nt.links.new(sep.outputs["X"], mul_u.inputs[0])

    add_u = nt.nodes.new("ShaderNodeMath")
    add_u.operation = "ADD"
    add_u.inputs[1].default_value = 0.5
    nt.links.new(mul_u.outputs["Value"], add_u.inputs[0])

    # v = CLOSE_EYE_Y / CLOSE_H + (z - eye_mid.z) * (px_z / CLOSE_H)
    sub_z = nt.nodes.new("ShaderNodeMath")
    sub_z.operation = "SUBTRACT"
    sub_z.inputs[1].default_value = eye_mid.z
    nt.links.new(sep.outputs["Z"], sub_z.inputs[0])

    mul_v = nt.nodes.new("ShaderNodeMath")
    mul_v.operation = "MULTIPLY"
    mul_v.inputs[1].default_value = px_z / CLOSE_H
    nt.links.new(sub_z.outputs["Value"], mul_v.inputs[0])

    add_v = nt.nodes.new("ShaderNodeMath")
    add_v.operation = "ADD"
    add_v.inputs[1].default_value = CLOSE_EYE_Y / CLOSE_H
    nt.links.new(mul_v.outputs["Value"], add_v.inputs[0])

    comb_uv = nt.nodes.new("ShaderNodeCombineXYZ")
    nt.links.new(add_u.outputs["Value"], comb_uv.inputs["X"])
    nt.links.new(add_v.outputs["Value"], comb_uv.inputs["Y"])

    proj_tex = nt.nodes.new("ShaderNodeTexImage")
    proj_tex.image = close_img
    proj_tex.extension = "EXTEND"
    nt.links.new(comb_uv.outputs["Vector"], proj_tex.inputs["Vector"])

    # Compute smooth elliptical facial mask + front-normal mask + mouth-cavity cutoff
    # Normalized X/Z over entire core face (eyes, brows, nose, cheeks, lips, stubble)
    abs_x = nt.nodes.new("ShaderNodeMath")
    abs_x.operation = "ABSOLUTE"
    nt.links.new(sep.outputs["X"], abs_x.inputs[0])

    nx = nt.nodes.new("ShaderNodeMath")
    nx.operation = "DIVIDE"
    nx.inputs[1].default_value = 0.070
    nt.links.new(abs_x.outputs["Value"], nx.inputs[0])

    sub_fc = nt.nodes.new("ShaderNodeMath")
    sub_fc.operation = "SUBTRACT"
    sub_fc.inputs[1].default_value = anchors["face_center_z"]
    nt.links.new(sep.outputs["Z"], sub_fc.inputs[0])

    abs_z = nt.nodes.new("ShaderNodeMath")
    abs_z.operation = "ABSOLUTE"
    nt.links.new(sub_fc.outputs["Value"], abs_z.inputs[0])

    nz = nt.nodes.new("ShaderNodeMath")
    nz.operation = "DIVIDE"
    nz.inputs[1].default_value = 0.090
    nt.links.new(abs_z.outputs["Value"], nz.inputs[0])

    # Elliptical radius = sqrt(nx^2 + nz^2)
    nx2 = nt.nodes.new("ShaderNodeMath")
    nx2.operation = "POWER"
    nx2.inputs[1].default_value = 2.0
    nt.links.new(nx.outputs["Value"], nx2.inputs[0])

    nz2 = nt.nodes.new("ShaderNodeMath")
    nz2.operation = "POWER"
    nz2.inputs[1].default_value = 2.0
    nt.links.new(nz.outputs["Value"], nz2.inputs[0])

    sum_r2 = nt.nodes.new("ShaderNodeMath")
    sum_r2.operation = "ADD"
    nt.links.new(nx2.outputs["Value"], sum_r2.inputs[0])
    nt.links.new(nz2.outputs["Value"], sum_r2.inputs[1])

    rad = nt.nodes.new("ShaderNodeMath")
    rad.operation = "SQRT"
    nt.links.new(sum_r2.outputs["Value"], rad.inputs[0])

    # Soft radial falloff: 1.0 over entire inner face (r<=0.74), feathering to 0 at r>=1.02
    ellipse_ramp = nt.nodes.new("ShaderNodeMapRange")
    ellipse_ramp.clamp = True
    ellipse_ramp.interpolation_type = "SMOOTHSTEP"
    ellipse_ramp.inputs["From Min"].default_value = 0.74
    ellipse_ramp.inputs["From Max"].default_value = 1.02
    ellipse_ramp.inputs["To Min"].default_value = 1.0
    ellipse_ramp.inputs["To Max"].default_value = 0.0
    nt.links.new(rad.outputs["Value"], ellipse_ramp.inputs["Value"])

    # Front-facing normal weight: character faces -Y, so front normal has N.y < 0
    sep_n = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Normal"], sep_n.inputs["Vector"])
    neg_ny = nt.nodes.new("ShaderNodeMath")
    neg_ny.operation = "MULTIPLY"
    neg_ny.inputs[1].default_value = -1.0
    nt.links.new(sep_n.outputs["Y"], neg_ny.inputs[0])

    norm_ramp = nt.nodes.new("ShaderNodeMapRange")
    norm_ramp.clamp = True
    norm_ramp.interpolation_type = "SMOOTHSTEP"
    norm_ramp.inputs["From Min"].default_value = 0.15
    norm_ramp.inputs["From Max"].default_value = 0.55
    norm_ramp.inputs["To Min"].default_value = 0.0
    norm_ramp.inputs["To Max"].default_value = 1.0
    nt.links.new(neg_ny.outputs["Value"], norm_ramp.inputs["Value"])

    # Chin bottom cutoff keeps jacket collar from ever projecting onto jaw/neck
    chin_ramp = nt.nodes.new("ShaderNodeMapRange")
    chin_ramp.clamp = True
    chin_ramp.interpolation_type = "SMOOTHSTEP"
    chin_ramp.inputs["From Min"].default_value = anchors["chin_cut_z"]
    chin_ramp.inputs["From Max"].default_value = anchors["chin_cut_z"] + 0.025
    chin_ramp.inputs["To Min"].default_value = 0.0
    chin_ramp.inputs["To Max"].default_value = 1.0
    nt.links.new(sep.outputs["Z"], chin_ramp.inputs["Value"])

    # Front Y depth gate (keeps inside-mouth / deep throat cavities untouched)
    y_ramp = nt.nodes.new("ShaderNodeMapRange")
    y_ramp.clamp = True
    y_ramp.interpolation_type = "SMOOTHSTEP"
    y_ramp.inputs["From Min"].default_value = eye_mid.y - 0.005
    y_ramp.inputs["From Max"].default_value = eye_mid.y + 0.015
    y_ramp.inputs["To Min"].default_value = 1.0
    y_ramp.inputs["To Max"].default_value = 0.0
    nt.links.new(sep.outputs["Y"], y_ramp.inputs["Value"])

    mask_1 = nt.nodes.new("ShaderNodeMath")
    mask_1.operation = "MULTIPLY"
    nt.links.new(ellipse_ramp.outputs["Result"], mask_1.inputs[0])
    nt.links.new(norm_ramp.outputs["Result"], mask_1.inputs[1])

    mask_2 = nt.nodes.new("ShaderNodeMath")
    mask_2.operation = "MULTIPLY"
    nt.links.new(mask_1.outputs["Value"], mask_2.inputs[0])
    nt.links.new(chin_ramp.outputs["Result"], mask_2.inputs[1])

    mask_final = nt.nodes.new("ShaderNodeMath")
    mask_final.operation = "MULTIPLY"
    nt.links.new(mask_2.outputs["Value"], mask_final.inputs[0])
    nt.links.new(y_ramp.outputs["Result"], mask_final.inputs[1])

    mix_col = nt.nodes.new("ShaderNodeMix")
    mix_col.data_type = "RGBA"
    nt.links.new(mask_final.outputs["Value"], mix_col.inputs["Factor"])
    nt.links.new(base_bc.outputs["Color"], mix_col.inputs["A"])
    nt.links.new(proj_tex.outputs["Color"], mix_col.inputs["B"])

    nt.links.new(mix_col.outputs["Result"], emit.inputs["Color"])
    return mat


def apply_jarvis_face_and_skin_texture(
    basemesh: bpy.types.Object,
    eyes_obj: bpy.types.Object,
    close_ref_path: str,
    baked_out_path: str,
) -> bpy.types.Image:
    """Bake landmark-aligned close.png facial identity seamlessly onto hm08 skin texture."""
    # Find existing diffuse image from basemesh material
    base_skin_img: bpy.types.Image | None = None
    orig_mats = [slot.material for slot in basemesh.material_slots]
    for mat in orig_mats:
        if mat and mat.use_nodes:
            for node in mat.node_tree.nodes:
                if node.type == "TEX_IMAGE" and node.image is not None:
                    base_skin_img = node.image
                    break
        if base_skin_img is not None:
            break

    if base_skin_img is None:
        raise RuntimeError("Base MPFB skin diffuse image was not found on basemesh.")

    close_img = bpy.data.images.load(close_ref_path, check_existing=True)
    anchors = _compute_face_anchors(basemesh, eyes_obj)

    bake_img = bpy.data.images.new("JarvisSkinBaked", width=2048, height=2048, alpha=False)
    bake_mat = _build_projection_bake_material(basemesh, base_skin_img, close_img, anchors)

    # Target node inside bake_mat for Cycles bake output
    bake_tex_node = bake_mat.node_tree.nodes.new("ShaderNodeTexImage")
    bake_tex_node.image = bake_img
    bake_mat.node_tree.nodes.active = bake_tex_node

    # Temporarily isolate basemesh for fast Cycles Emit bake
    prev_engine = bpy.context.scene.render.engine
    bpy.context.scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.refresh_devices()
    has_gpu = any(d.type == "OPTIX" for d in prefs.devices)
    if has_gpu:
        for d in prefs.devices:
            d.use = d.type == "OPTIX"
        bpy.context.scene.cycles.device = "GPU"
    else:
        bpy.context.scene.cycles.device = "CPU"
    bpy.context.scene.cycles.samples = 4
    bpy.context.scene.cycles.bake_type = "EMIT"
    bpy.context.scene.render.bake.margin = 12

    # Assign temporary bake material cleanly across basemesh slots
    slot_backups = list(basemesh.data.materials)
    basemesh.data.materials.clear()
    basemesh.data.materials.append(bake_mat)

    bpy.ops.object.select_all(action="DESELECT")
    basemesh.select_set(True)
    bpy.context.view_layer.objects.active = basemesh
    bpy.ops.object.bake(type="EMIT")

    os.makedirs(os.path.dirname(baked_out_path), exist_ok=True)
    bake_img.filepath_raw = baked_out_path
    bake_img.file_format = "PNG"
    bake_img.save()
    bake_img.pack()

    # Restore clean glTF-compatible PBR material with baked texture + subtle pore bump
    basemesh.data.materials.clear()
    skin_pbr = bpy.data.materials.new("JarvisSkinPBR")
    skin_pbr.use_nodes = True
    nt = skin_pbr.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.inputs["Roughness"].default_value = 0.56
    if "Specular IOR Level" in bsdf.inputs:
        bsdf.inputs["Specular IOR Level"].default_value = 0.35

    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = bake_img
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])

    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])
    basemesh.data.materials.append(skin_pbr)

    bpy.data.materials.remove(bake_mat)
    bpy.context.scene.render.engine = prev_engine
    return bake_img
