"""Build groomed hair, charcoal half-zip shirt, UV-baked jacket, emblem, trousers, and shoes."""

import math
import os
from typing import Any

import bmesh
import bpy
from bl_ext.blender_org.mpfb.services.humanservice import HumanService
from bl_ext.blender_org.mpfb.services.locationservice import LocationService
from mathutils import Matrix, Vector
from mathutils.kdtree import KDTree


def _make_pbr_mat(
    name: str,
    color: tuple[float, float, float, float],
    *,
    roughness: float = 0.5,
    metallic: float = 0.0,
    emission: tuple[float, float, float, float] | None = None,
    emission_strength: float = 0.0,
) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Base Color"].default_value = color
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    if emission is not None and "Emission Color" in bsdf.inputs:
        bsdf.inputs["Emission Color"].default_value = emission
        bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def _helper_vertex_indices(basemesh: bpy.types.Object) -> set[int]:
    excluded_groups = {
        vg.index
        for vg in basemesh.vertex_groups
        if vg.name in {"HelperGeometry", "JointCubes", "genitals"}
    }
    if not excluded_groups:
        return set()
    return {
        v.index
        for v in basemesh.data.vertices
        if any(g.group in excluded_groups for g in v.groups)
    }


def _duplicate_body_region(
    basemesh: bpy.types.Object,
    name: str,
    keep_face_fn,
    *,
    offset_m: float = 0.005,
    thickness_m: float = 0.002,
    smooth_iters: int = 2,
    post_deform_fn=None,
) -> bpy.types.Object:
    helper_verts = _helper_vertex_indices(basemesh)

    mesh_copy = basemesh.data.copy()
    obj = bpy.data.objects.new(name, mesh_copy)
    bpy.context.collection.objects.link(obj)
    obj.matrix_world = basemesh.matrix_world.copy()

    if obj.data.shape_keys:
        obj.shape_key_clear()
    obj.modifiers.clear()
    obj.data.materials.clear()

    bm = bmesh.new()
    bm.from_mesh(obj.data)
    bm.verts.ensure_lookup_table()
    bm.faces.ensure_lookup_table()

    to_delete = [
        f
        for f in bm.faces
        if any(v.index in helper_verts for v in f.verts) or not keep_face_fn(f)
    ]
    bmesh.ops.delete(bm, geom=to_delete, context="FACES")

    loose = [v for v in bm.verts if not v.link_faces]
    if loose:
        bmesh.ops.delete(bm, geom=loose, context="VERT")

    bm.normal_update()
    for _ in range(smooth_iters):
        bmesh.ops.smooth_vert(
            bm,
            verts=bm.verts[:],
            factor=0.32,
            use_axis_x=True,
            use_axis_y=True,
            use_axis_z=True,
        )
    bm.normal_update()
    if offset_m != 0.0:
        for v in bm.verts:
            v.co += v.normal * offset_m

    if post_deform_fn is not None:
        post_deform_fn(bm)

    bm.to_mesh(obj.data)
    bm.free()

    for poly in obj.data.polygons:
        poly.use_smooth = True

    if thickness_m > 0.0:
        mod = obj.modifiers.new("Solidify", "SOLIDIFY")
        mod.thickness = thickness_m
        mod.offset = 1.0
        mod.use_rim = True
        bpy.context.view_layer.objects.active = obj
        bpy.ops.object.modifier_apply(modifier=mod.name)

    return obj


def _bind_clothes_to_rig(
    clothes_obj: bpy.types.Object,
    basemesh: bpy.types.Object,
    rig: bpy.types.Object,
) -> None:
    bone_names = {b.name for b in rig.data.bones}
    src_idx_to_name = {
        vg.index: vg.name for vg in basemesh.vertex_groups if vg.name in bone_names
    }
    helper_verts = _helper_vertex_indices(basemesh)

    kd = KDTree(len(basemesh.data.vertices))
    for i, v in enumerate(basemesh.data.vertices):
        if i not in helper_verts:
            kd.insert(v.co, i)
    kd.balance()

    clothes_obj.vertex_groups.clear()
    dst_groups: dict[str, bpy.types.VertexGroup] = {}
    for vi, v in enumerate(clothes_obj.data.vertices):
        _, src_i, _ = kd.find(v.co)
        for g in basemesh.data.vertices[src_i].groups:
            gname = src_idx_to_name.get(g.group)
            if not gname or g.weight <= 1e-4:
                continue
            dst_vg = dst_groups.get(gname)
            if dst_vg is None:
                dst_vg = clothes_obj.vertex_groups.new(name=gname)
                dst_groups[gname] = dst_vg
            dst_vg.add([vi], g.weight, "REPLACE")

    clothes_obj.parent = rig
    mod = clothes_obj.modifiers.new("Armature", "ARMATURE")
    mod.object = rig


def _bone_z(rig: bpy.types.Object, bone_name: str, default: float) -> float:
    b = rig.data.bones.get(bone_name)
    if b is None:
        return default
    return (rig.matrix_world @ b.head_local).z


def _in_neck_hole(c: Vector) -> bool:
    """True only inside the upper neck cylinder well above the clavicles and ~2cm below chin."""
    neck_r = math.hypot(c.x, c.y + 0.028)
    collar_top = 1.498 + max(0.0, c.y + 0.06) * 0.25
    return neck_r < 0.068 and c.z > collar_top


def _style_hair_material(hair_obj: bpy.types.Object) -> None:
    for slot in hair_obj.material_slots:
        mat = slot.material
        if not mat or not mat.use_nodes:
            continue
        if hasattr(mat, "blend_method"):
            mat.blend_method = "CLIP"
        if hasattr(mat, "alpha_threshold"):
            mat.alpha_threshold = 0.28
        nt = mat.node_tree
        bsdf = next((n for n in nt.nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bsdf:
            hue = nt.nodes.new("ShaderNodeHueSaturation")
            hue.inputs["Value"].default_value = 0.14
            hue.inputs["Saturation"].default_value = 0.25
            base_in = bsdf.inputs["Base Color"]
            if base_in.links:
                nt.links.new(base_in.links[0].from_socket, hue.inputs["Color"])
                nt.links.new(hue.outputs["Color"], base_in)
            else:
                base_in.default_value = (0.018, 0.016, 0.015, 1.0)
            bsdf.inputs["Roughness"].default_value = 0.58


def _build_side_parted_hair(basemesh: bpy.types.Object, rig: bpy.types.Object) -> bpy.types.Object:
    """Combine textured MPFB2 short02 swept crown + short04 nape/sides matching close.png."""
    user_data = LocationService.get_user_data()
    hair_nape = HumanService.add_mhclo_asset(
        os.path.join(user_data, "hair", "short04", "short04.mhclo"),
        basemesh,
        asset_type="Hair",
        subdiv_levels=0,
        material_type="MAKESKIN",
    )
    hair_nape.name = "JarvisHairNape"
    _style_hair_material(hair_nape)

    hair_top = HumanService.add_mhclo_asset(
        os.path.join(user_data, "hair", "short02", "short02.mhclo"),
        basemesh,
        asset_type="Hair",
        subdiv_levels=0,
        material_type="MAKESKIN",
    )
    hair_top.name = "JarvisHair"
    _style_hair_material(hair_top)

    top_z = max(v.co.z for v in hair_top.data.vertices)
    for v in hair_top.data.vertices:
        dz = max(0.0, (v.co.z - (top_z - 0.10)) / 0.10)
        if v.co.z < 1.695 and abs(v.co.x) > 0.055:
            v.co.x *= 0.92
            v.co.z += 0.018
        if v.co.y < -0.02 and v.co.z > 1.73:
            v.co.z += 0.014 * dz * (0.95 if v.co.x < 0.03 else 0.55)
            v.co.y += 0.004 * dz
    hair_top.data.update()

    scalp_vg = basemesh.vertex_groups.get("scalp")
    scalp_idx = scalp_vg.index if scalp_vg else -1
    head_bone_z = _bone_z(rig, "head", 1.647)

    def keep_scalp_cap(face: bmesh.types.BMFace) -> bool:
        c = face.calc_center_median()
        if c.z < head_bone_z + 0.025:
            return False
        if scalp_idx >= 0:
            hits = sum(
                1
                for v in face.verts
                if any(g.group == scalp_idx for g in basemesh.data.vertices[v.index].groups)
            )
            return hits >= 3
        return False

    cap = _duplicate_body_region(
        basemesh,
        "JarvisHairCap",
        keep_scalp_cap,
        offset_m=0.0005,
        thickness_m=0.0,
        smooth_iters=1,
    )
    cap.data.materials.append(
        _make_pbr_mat("JarvisHairCapMat", (0.018, 0.016, 0.015, 1.0), roughness=0.75)
    )
    cap.vertex_groups.clear()
    vg = cap.vertex_groups.new(name="head")
    vg.add(list(range(len(cap.data.vertices))), 1.0, "REPLACE")
    cap.parent = rig
    mod = cap.modifiers.new("Armature", "ARMATURE")
    mod.object = rig

    return hair_top


def _build_inner_shirt(basemesh: bpy.types.Object, rig: bpy.types.Object) -> bpy.types.Object:
    pelvis_z = _bone_z(rig, "pelvis.L", 0.96)
    shirt_mat = _make_pbr_mat(
        "JarvisInnerShirtMat",
        (0.038, 0.042, 0.050, 1.0),
        roughness=0.82,
        metallic=0.02,
    )
    zip_mat = _make_pbr_mat(
        "JarvisShirtZipMat",
        (0.18, 0.21, 0.25, 1.0),
        roughness=0.32,
        metallic=0.82,
    )

    def keep_shirt(face: bmesh.types.BMFace) -> bool:
        c = face.calc_center_median()
        if c.z < pelvis_z - 0.015 or c.z > 1.56 or abs(c.x) > 0.21:
            return False
        if _in_neck_hole(c):
            return False
        return True

    shirt = _duplicate_body_region(
        basemesh,
        "JarvisInnerShirt",
        keep_shirt,
        offset_m=0.004,
        thickness_m=0.0022,
        smooth_iters=3,
    )
    shirt.data.materials.append(shirt_mat)
    shirt.data.materials.append(zip_mat)

    for p in shirt.data.polygons:
        c = p.center
        if c.y < -0.04 and abs(c.x) < 0.0045 and c.z > 1.32:
            p.material_index = 1

    _bind_clothes_to_rig(shirt, basemesh, rig)
    return shirt


def _bake_smooth_jacket_texture(
    jacket: bpy.types.Object,
    pelvis_z: float,
    shoulder_z: float,
    wrist_x_max: float,
    wrist_z_min: float,
) -> bpy.types.Image:
    """Bake anti-aliased Cycles UV color map for leather panels, silver piping, and cyan cuffs."""
    bpy.ops.object.select_all(action="DESELECT")
    jacket.select_set(True)
    bpy.context.view_layer.objects.active = jacket
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(60.0), island_margin=0.015)
    bpy.ops.object.mode_set(mode="OBJECT")

    bake_img = bpy.data.images.new("JarvisJacketAlbedo", width=1024, height=1024, alpha=False)
    bake_mat = bpy.data.materials.new("JarvisJacketBakeTemp")
    bake_mat.use_nodes = True
    nt = bake_mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    emit = nt.nodes.new("ShaderNodeEmission")
    nt.links.new(emit.outputs["Emission"], out.inputs["Surface"])

    # Compute clean mathematical panel & stripe masks from world Position
    geom = nt.nodes.new("ShaderNodeNewGeometry")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    nt.links.new(geom.outputs["Position"], sep.inputs["Vector"])

    # abs(X)
    abs_x = nt.nodes.new("ShaderNodeMath")
    abs_x.operation = "ABSOLUTE"
    nt.links.new(sep.outputs["X"], abs_x.inputs[0])

    # Leather grain micro-variation
    noise = nt.nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 180.0
    noise.inputs["Detail"].default_value = 6.0
    nt.links.new(geom.outputs["Position"], noise.inputs["Vector"])

    # Base color mix: deep black-graphite leather matching main.png
    col_leather = nt.nodes.new("ShaderNodeMix")
    col_leather.data_type = "RGBA"
    col_leather.inputs["A"].default_value = (0.015, 0.017, 0.022, 1.0)
    col_leather.inputs["B"].default_value = (0.026, 0.030, 0.038, 1.0)
    nt.links.new(noise.outputs["Fac"], col_leather.inputs["Factor"])

    # Shoulder diagonal line: z_line = shoulder_z - (ax - 0.06) * 0.56
    sub_ax = nt.nodes.new("ShaderNodeMath")
    sub_ax.operation = "SUBTRACT"
    sub_ax.inputs[1].default_value = 0.06
    nt.links.new(abs_x.outputs["Value"], sub_ax.inputs[0])

    mul_slope = nt.nodes.new("ShaderNodeMath")
    mul_slope.operation = "MULTIPLY"
    mul_slope.inputs[1].default_value = 0.56
    nt.links.new(sub_ax.outputs["Value"], mul_slope.inputs[0])

    line_top_z = nt.nodes.new("ShaderNodeMath")
    line_top_z.operation = "SUBTRACT"
    line_top_z.inputs[0].default_value = shoulder_z - 0.015
    nt.links.new(mul_slope.outputs["Value"], line_top_z.inputs[1])

    # Delta above shoulder diagonal -> navy yoke above line!
    diff_yoke = nt.nodes.new("ShaderNodeMath")
    diff_yoke.operation = "SUBTRACT"
    nt.links.new(sep.outputs["Z"], diff_yoke.inputs[0])
    nt.links.new(line_top_z.outputs["Value"], diff_yoke.inputs[1])

    yoke_mask = nt.nodes.new("ShaderNodeMapRange")
    yoke_mask.clamp = True
    yoke_mask.inputs["From Min"].default_value = 0.0
    yoke_mask.inputs["From Max"].default_value = 0.008
    nt.links.new(diff_yoke.outputs["Value"], yoke_mask.inputs["Value"])

    # Shoulder silver stripe: |diff_yoke| < 0.008 and 0.055 < ax < 0.21
    abs_yoke_d = nt.nodes.new("ShaderNodeMath")
    abs_yoke_d.operation = "ABSOLUTE"
    nt.links.new(diff_yoke.outputs["Value"], abs_yoke_d.inputs[0])

    stripe_top = nt.nodes.new("ShaderNodeMapRange")
    stripe_top.clamp = True
    stripe_top.inputs["From Min"].default_value = 0.005
    stripe_top.inputs["From Max"].default_value = 0.010
    stripe_top.inputs["To Min"].default_value = 1.0
    stripe_top.inputs["To Max"].default_value = 0.0
    nt.links.new(abs_yoke_d.outputs["Value"], stripe_top.inputs["Value"])

    ax_gate_top = nt.nodes.new("ShaderNodeMapRange")
    ax_gate_top.clamp = True
    ax_gate_top.inputs["From Min"].default_value = 0.20
    ax_gate_top.inputs["From Max"].default_value = 0.22
    ax_gate_top.inputs["To Min"].default_value = 1.0
    ax_gate_top.inputs["To Max"].default_value = 0.0
    nt.links.new(abs_x.outputs["Value"], ax_gate_top.inputs["Value"])

    stripe_top_masked = nt.nodes.new("ShaderNodeMath")
    stripe_top_masked.operation = "MULTIPLY"
    nt.links.new(stripe_top.outputs["Result"], stripe_top_masked.inputs[0])
    nt.links.new(ax_gate_top.outputs["Result"], stripe_top_masked.inputs[1])

    # Mix deep navy leather shoulder yoke over black-graphite body
    mix_yoke = nt.nodes.new("ShaderNodeMix")
    mix_yoke.data_type = "RGBA"
    mix_yoke.inputs["B"].default_value = (0.024, 0.038, 0.068, 1.0)
    nt.links.new(yoke_mask.outputs["Result"], mix_yoke.inputs["Factor"])
    nt.links.new(col_leather.outputs["Result"], mix_yoke.inputs["A"])

    # Mix crisp silver shoulder piping
    mix_silver = nt.nodes.new("ShaderNodeMix")
    mix_silver.data_type = "RGBA"
    mix_silver.inputs["B"].default_value = (0.36, 0.40, 0.46, 1.0)
    nt.links.new(stripe_top_masked.outputs["Value"], mix_silver.inputs["Factor"])
    nt.links.new(mix_yoke.outputs["Result"], mix_silver.inputs["A"])

    # Front placket zipper trim (ax between 0.042 and 0.052, front y < -0.02)
    placket_gate = nt.nodes.new("ShaderNodeMapRange")
    placket_gate.clamp = True
    placket_gate.inputs["From Min"].default_value = 0.050
    placket_gate.inputs["From Max"].default_value = 0.056
    placket_gate.inputs["To Min"].default_value = 1.0
    placket_gate.inputs["To Max"].default_value = 0.0
    nt.links.new(abs_x.outputs["Value"], placket_gate.inputs["Value"])

    front_y = nt.nodes.new("ShaderNodeMapRange")
    front_y.clamp = True
    front_y.inputs["From Min"].default_value = -0.04
    front_y.inputs["From Max"].default_value = -0.01
    front_y.inputs["To Min"].default_value = 1.0
    front_y.inputs["To Max"].default_value = 0.0
    nt.links.new(sep.outputs["Y"], front_y.inputs["Value"])

    zip_mask = nt.nodes.new("ShaderNodeMath")
    zip_mask.operation = "MULTIPLY"
    nt.links.new(placket_gate.outputs["Result"], zip_mask.inputs[0])
    nt.links.new(front_y.outputs["Result"], zip_mask.inputs[1])

    mix_zip = nt.nodes.new("ShaderNodeMix")
    mix_zip.data_type = "RGBA"
    mix_zip.inputs["B"].default_value = (0.34, 0.38, 0.44, 1.0)
    nt.links.new(zip_mask.outputs["Value"], mix_zip.inputs["Factor"])
    nt.links.new(mix_silver.outputs["Result"], mix_zip.inputs["A"])

    nt.links.new(mix_zip.outputs["Result"], emit.inputs["Color"])

    bake_tex = nt.nodes.new("ShaderNodeTexImage")
    bake_tex.image = bake_img
    nt.nodes.active = bake_tex

    prev_engine = bpy.context.scene.render.engine
    bpy.context.scene.render.engine = "CYCLES"
    bpy.context.scene.cycles.samples = 2
    bpy.context.scene.cycles.bake_type = "EMIT"
    bpy.context.scene.render.bake.margin = 8

    jacket.data.materials.clear()
    jacket.data.materials.append(bake_mat)
    bpy.ops.object.bake(type="EMIT")

    jacket.data.materials.clear()
    bpy.data.materials.remove(bake_mat)
    bpy.context.scene.render.engine = prev_engine

    bake_img.pack()
    return bake_img


def _build_jacket_and_emblem(
    basemesh: bpy.types.Object, rig: bpy.types.Object
) -> tuple[bpy.types.Object, bpy.types.Object]:
    pelvis_z = _bone_z(rig, "pelvis.L", 0.96)
    shoulder_z = _bone_z(rig, "clavicle.L", 1.44)
    wrist_l_b = rig.data.bones.get("wrist.L")
    wrist_x_max = abs((rig.matrix_world @ wrist_l_b.head_local).x) if wrist_l_b else 0.62
    wrist_z_min = (rig.matrix_world @ wrist_l_b.head_local).z if wrist_l_b else 0.88

    def keep_jacket(face: bmesh.types.BMFace) -> bool:
        c = face.calc_center_median()
        if c.z > 1.56 or c.z < pelvis_z - 0.045:
            return False
        if _in_neck_hole(c):
            return False
        if c.y < -0.02 and abs(c.x) < 0.044:
            return False
        if abs(c.x) > 0.23 and (abs(c.x) > wrist_x_max - 0.015 or c.z < wrist_z_min + 0.018):
            return False
        return True

    jacket = _duplicate_body_region(
        basemesh,
        "JarvisJacket",
        keep_jacket,
        offset_m=0.0085,
        thickness_m=0.0035,
        smooth_iters=3,
    )

    jacket_img = _bake_smooth_jacket_texture(jacket, pelvis_z, shoulder_z, wrist_x_max, wrist_z_min)

    jacket_pbr = bpy.data.materials.new("JarvisJacketPBR")
    jacket_pbr.use_nodes = True
    nt = jacket_pbr.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Roughness"].default_value = 0.56
    bsdf.inputs["Metallic"].default_value = 0.04
    tex = nt.nodes.new("ShaderNodeTexImage")
    tex.image = jacket_img
    nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    jacket.data.materials.append(jacket_pbr)

    # Separate crisp cyan L-cuff strips attached directly on forearms so glow is razor-sharp
    mat_cyan = _make_pbr_mat(
        "JarvisCyanAccent",
        (0.15, 0.85, 1.0, 1.0),
        roughness=0.18,
        metallic=0.10,
        emission=(0.18, 0.88, 1.0, 1.0),
        emission_strength=1.9,
    )
    jacket.data.materials.append(mat_cyan)

    # Clean L-shaped cyan cuff strips along outer forearm near wrist
    cuff_start_x = wrist_x_max - 0.135
    for p in jacket.data.polygons:
        c = p.center
        ax = abs(c.x)
        if ax > cuff_start_x and c.z < wrist_z_min + 0.18:
            near_ring = ax > wrist_x_max - 0.050 and p.normal.z > -0.1
            near_stripe = ax > cuff_start_x and p.normal.z > 0.18 and abs(c.y) < 0.045
            if near_ring or near_stripe:
                p.material_index = 1

    _bind_clothes_to_rig(jacket, basemesh, rig)

    # Hexagonal cyan JARVIS chest emblem on left chest (+X side, front -Y)
    chest_z = shoulder_z - 0.105
    chest_x = 0.095
    bpy.context.view_layer.update()
    deps = bpy.context.evaluated_depsgraph_get()
    hit, loc, norm, _ = jacket.ray_cast(
        Vector((chest_x, -0.45, chest_z)),
        Vector((0.0, 1.0, 0.0)),
        depsgraph=deps,
    )
    if not hit:
        loc = Vector((chest_x, -0.125, chest_z))
        norm = Vector((0.15, -0.97, 0.15)).normalized()

    bm = bmesh.new()
    r_outer, r_mid, r_inner = 0.025, 0.019, 0.009
    pts_outer, pts_mid, pts_inner = [], [], []
    for k in range(6):
        ang = math.radians(30 + k * 60)
        ca, sa = math.cos(ang), math.sin(ang)
        pts_outer.append(bm.verts.new((ca * r_outer, sa * r_outer, 0.001)))
        pts_mid.append(bm.verts.new((ca * r_mid, sa * r_mid, 0.0025)))
        pts_inner.append(bm.verts.new((ca * r_inner, sa * r_inner, 0.0032)))

    for k in range(6):
        kn = (k + 1) % 6
        f_ring = bm.faces.new((pts_outer[k], pts_outer[kn], pts_mid[kn], pts_mid[k]))
        f_ring.material_index = 0
        f_cyan = bm.faces.new((pts_mid[k], pts_mid[kn], pts_inner[kn], pts_inner[k]))
        f_cyan.material_index = 1

    f_core = bm.faces.new(pts_inner)
    f_core.material_index = 0
    bm.normal_update()

    emblem_mesh = bpy.data.meshes.new("JarvisChestEmblemMesh")
    bm.to_mesh(emblem_mesh)
    bm.free()

    emblem = bpy.data.objects.new("JarvisChestEmblem", emblem_mesh)
    bpy.context.collection.objects.link(emblem)
    emblem.data.materials.append(
        _make_pbr_mat("JarvisEmblemFrame", (0.03, 0.04, 0.055, 1.0), roughness=0.25, metallic=0.85)
    )
    emblem.data.materials.append(mat_cyan)

    rot_q = Vector((0, 0, 1)).rotation_difference(norm.normalized())
    emblem.matrix_world = (
        Matrix.Translation(loc + norm.normalized() * 0.0035) @ rot_q.to_matrix().to_4x4()
    )
    bpy.context.view_layer.objects.active = emblem
    emblem.select_set(True)
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    emblem.select_set(False)

    _bind_clothes_to_rig(emblem, basemesh, rig)
    return jacket, emblem


def _build_trousers(basemesh: bpy.types.Object, rig: bpy.types.Object) -> bpy.types.Object:
    waist_z = _bone_z(rig, "spine05", 1.02)
    ankle_z = _bone_z(rig, "foot.L", 0.085)

    mat_pants = _make_pbr_mat(
        "JarvisTrousersNavy", (0.025, 0.038, 0.068, 1.0), roughness=0.80, metallic=0.02
    )

    def keep_trousers(face: bmesh.types.BMFace) -> bool:
        c = face.calc_center_median()
        return ankle_z - 0.018 <= c.z <= waist_z

    trousers = _duplicate_body_region(
        basemesh,
        "JarvisTrousers",
        keep_trousers,
        offset_m=0.0085,
        thickness_m=0.0025,
        smooth_iters=3,
    )
    trousers.data.materials.append(mat_pants)
    _bind_clothes_to_rig(trousers, basemesh, rig)
    return trousers


def _build_shoes(basemesh: bpy.types.Object, rig: bpy.types.Object) -> bpy.types.Object:
    user_data = LocationService.get_user_data()
    ankle_z = _bone_z(rig, "foot.L", 0.085)
    shoes = HumanService.add_mhclo_asset(
        os.path.join(user_data, "clothes", "shoes02", "shoes02.mhclo"),
        basemesh,
        asset_type="Clothes",
        subdiv_levels=0,
        material_type="MAKESKIN",
    )
    shoes.name = "JarvisShoes"

    # Trim ALL sock tube vertices cleanly inside shoe height so zero flap protrudes out of trousers
    bm = bmesh.new()
    bm.from_mesh(shoes.data)
    bm.faces.ensure_lookup_table()
    sock_faces = [f for f in bm.faces if f.calc_center_median().z > ankle_z - 0.008]
    if sock_faces:
        bmesh.ops.delete(bm, geom=sock_faces, context="FACES")
        loose = [v for v in bm.verts if not v.link_faces]
        if loose:
            bmesh.ops.delete(bm, geom=loose, context="VERT")
    bm.to_mesh(shoes.data)
    bm.free()

    mat_upper = _make_pbr_mat(
        "JarvisShoeUpper", (0.025, 0.028, 0.034, 1.0), roughness=0.45, metallic=0.10
    )
    mat_sole = _make_pbr_mat(
        "JarvisShoeSole", (0.08, 0.088, 0.105, 1.0), roughness=0.62, metallic=0.10
    )
    shoes.data.materials.clear()
    shoes.data.materials.append(mat_upper)
    shoes.data.materials.append(mat_sole)
    for p in shoes.data.polygons:
        if p.center.z < 0.028:
            p.material_index = 1

    return shoes


def mask_covered_body_faces(basemesh: bpy.types.Object, rig: bpy.types.Object) -> int:
    """Remove HelperGeometry/JointCubes and covered body faces in Edit Mode (keeps shape keys)."""
    wrist_l_b = rig.data.bones.get("wrist.L")
    wrist_x = abs((rig.matrix_world @ wrist_l_b.head_local).x) if wrist_l_b else 0.62
    wrist_z = (rig.matrix_world @ wrist_l_b.head_local).z if wrist_l_b else 0.88
    helper_verts = _helper_vertex_indices(basemesh)

    bpy.ops.object.select_all(action="DESELECT")
    basemesh.select_set(True)
    bpy.context.view_layer.objects.active = basemesh
    bpy.ops.object.mode_set(mode="EDIT")
    bm = bmesh.from_edit_mesh(basemesh.data)
    bm.faces.ensure_lookup_table()

    covered = []
    for f in bm.faces:
        if any(v.index in helper_verts for v in f.verts):
            covered.append(f)
            continue
        c = f.calc_center_median()
        if (
            _in_neck_hole(c)
            or c.z >= 1.56
            or (math.hypot(c.x, c.y + 0.028) < 0.072 and c.z >= 1.475)
        ):
            continue
        if abs(c.x) >= wrist_x - 0.035 or (abs(c.x) > 0.25 and c.z < wrist_z + 0.035):
            continue
        covered.append(f)

    if covered:
        bmesh.ops.delete(bm, geom=covered, context="FACES")
        loose = [v for v in bm.verts if not v.link_faces]
        if loose:
            bmesh.ops.delete(bm, geom=loose, context="VERT")
    bmesh.update_edit_mesh(basemesh.data)
    bpy.ops.object.mode_set(mode="OBJECT")
    return len(covered)


def build_jarvis_outfit_and_hair(
    basemesh: bpy.types.Object, rig: bpy.types.Object
) -> dict[str, Any]:
    hair = _build_side_parted_hair(basemesh, rig)
    shirt = _build_inner_shirt(basemesh, rig)
    jacket, emblem = _build_jacket_and_emblem(basemesh, rig)
    trousers = _build_trousers(basemesh, rig)
    shoes = _build_shoes(basemesh, rig)
    return {
        "hair": hair,
        "shirt": shirt,
        "jacket": jacket,
        "emblem": emblem,
        "trousers": trousers,
        "shoes": shoes,
    }
