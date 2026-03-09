bl_info = {
    "name": "VB3 Buffer Baker (EFMI VB0-style)",
    "author": "LatanH2",
    "version": (1, 0, 0),
    "blender": (5, 0, 0),
    "location": "View3D > Sidebar > VB3 Baker",
    "description": "Rename selected objects with _Skin and bake Component?_VB3.buf using EFMI VB0-style exported vertex ordering.",
    "category": "Import-Export",
}

import bpy
import os
import re
import struct
import numpy as np

from bpy.props import StringProperty
from bpy.types import Operator, Panel


FLIP_WINDING = False
COMPONENT_RE = re.compile(r"(Component)\s+(\d+)", re.IGNORECASE)


def extract_component_label(obj_name: str):
    m = COMPONENT_RE.search(obj_name)
    if not m:
        return None, None
    component_num = int(m.group(2))
    return f"Component{component_num}", component_num


def is_skin_object(obj_name: str) -> bool:
    return obj_name.endswith("_Skin")


def ensure_triangulated(mesh: bpy.types.Mesh):
    non_triangles = [p.index for p in mesh.polygons if p.loop_total != 3]
    if non_triangles:
        raise RuntimeError(
            f'Mesh "{mesh.name}" is not fully triangulated. '
            f'Found {len(non_triangles)} non-triangle polygon(s). '
            f'Please triangulate the mesh first.'
        )


def sanitize_blender_data(arr: np.ndarray):
    if np.issubdtype(arr.dtype, np.floating):
        np.nan_to_num(arr, copy=False)


def fetch_data(data_source, data_name: str, numpy_dtype, size: int = 0):
    if size == 0:
        size = len(data_source)
    result = np.empty(size, dtype=numpy_dtype)
    data_source.foreach_get(data_name, result.ravel())
    return result


def get_sorted_uv_layers(mesh: bpy.types.Mesh):
    return sorted(list(mesh.uv_layers), key=lambda x: x.name.lower())


def get_sorted_color_layers(mesh: bpy.types.Mesh):
    layers = []

    if hasattr(mesh, "vertex_colors"):
        for layer in mesh.vertex_colors:
            layers.append(layer)

    if hasattr(mesh, "color_attributes"):
        existing = {layer.name for layer in layers}
        for attr in mesh.color_attributes:
            if attr.domain in {"CORNER", "FACE_CORNER"} and attr.name not in existing:
                layers.append(attr)

    unique = {}
    for layer in layers:
        unique[layer.name] = layer
    return [unique[name] for name in sorted(unique.keys(), key=lambda s: s.lower())]


def build_loop_dtype(mesh: bpy.types.Mesh):
    """
    Mirror the effective proxy loop data that EFMI uses for dedupe/order:
    - VertexId
    - Normal
    - Tangent
    - BitangentSign
    - all UV layers
    - all color layers
    """
    fields = [
        ("VERTEX_ID", np.uint32),
        ("NORMAL", np.float16, 3),
        ("TANGENT", np.float16, 3),
        ("BITANGENT_SIGN", np.float16),
    ]

    for uv_layer in get_sorted_uv_layers(mesh):
        safe_name = f"UV__{uv_layer.name}"
        fields.append((safe_name, np.float32, 2))

    for color_layer in get_sorted_color_layers(mesh):
        safe_name = f"COLOR__{color_layer.name}"
        fields.append((safe_name, np.float32, 4))

    return np.dtype(fields)


def build_loop_data_efmi_style(mesh: bpy.types.Mesh, flip_winding: bool):
    """
    This mirrors BlenderDataExtractor.get_loop_data() closely:
    - calc_tangents()
    - fetch loop data
    - optional winding flip
    - remove duplicates with stable first-seen order
    - return deduped vertex_ids
    """
    ensure_triangulated(mesh)

    # EFMI does this unconditionally in get_loop_data()
    mesh.calc_tangents()

    loop_count = len(mesh.loops)
    dtype = build_loop_dtype(mesh)
    loop_data = np.empty(loop_count, dtype=dtype)

    # VertexId
    vertex_ids = fetch_data(mesh.loops, "vertex_index", np.uint32, loop_count)
    sanitize_blender_data(vertex_ids)
    loop_data["VERTEX_ID"] = vertex_ids

    # Normal
    normals = fetch_data(mesh.loops, "normal", (np.float16, 3), loop_count)
    sanitize_blender_data(normals)
    loop_data["NORMAL"] = normals

    # Tangent
    tangents = fetch_data(mesh.loops, "tangent", (np.float16, 3), loop_count)
    sanitize_blender_data(tangents)
    loop_data["TANGENT"] = tangents

    # BitangentSign
    bitangent_signs = fetch_data(mesh.loops, "bitangent_sign", np.float16, loop_count)
    sanitize_blender_data(bitangent_signs)
    loop_data["BITANGENT_SIGN"] = bitangent_signs

    # UV layers
    for uv_layer in get_sorted_uv_layers(mesh):
        field_name = f"UV__{uv_layer.name}"
        uv = fetch_data(uv_layer.data, "uv", (np.float32, 2), loop_count)
        sanitize_blender_data(uv)
        loop_data[field_name] = uv

    # Color layers
    for color_layer in get_sorted_color_layers(mesh):
        field_name = f"COLOR__{color_layer.name}"

        color_data = np.zeros((loop_count, 4), dtype=np.float32)
        try:
            if hasattr(color_layer.data[0], "color"):
                raw = fetch_data(color_layer.data, "color", (np.float32, 4), loop_count)
                sanitize_blender_data(raw)
                color_data[:] = raw
        except Exception:
            # keep zeros if fetch fails
            pass

        loop_data[field_name] = color_data

    # EFMI flip_winding logic swaps every triangle's 0 and 2 loop rows
    if flip_winding:
        indices = np.arange(loop_count, dtype=np.int64).reshape(-1, 3)
        indices[:, [0, 2]] = indices[:, [2, 0]]
        indices = indices.flatten()
        loop_data = loop_data[indices]

    # EFMI remove_duplicates(keep_order=True):
    # np.unique(..., return_index=True) then sort(unique_index)
    _, unique_index = np.unique(loop_data, return_index=True)
    unique_index = np.sort(unique_index)
    deduped_loop_data = loop_data[unique_index]

    deduped_vertex_ids = deduped_loop_data["VERTEX_ID"].astype(np.uint32)

    debug_info = {
        "loop_count": loop_count,
        "exported_vertex_count": len(deduped_vertex_ids),
        "uv_layer_count": len(get_sorted_uv_layers(mesh)),
        "color_layer_count": len(get_sorted_color_layers(mesh)),
    }
    return deduped_vertex_ids, debug_info


def fetch_positions_undeformed(mesh: bpy.types.Mesh):
    """
    EFMI get_vertex_data() uses mesh.vertices -> undeformed_co for POSITION.
    """
    vertex_count = len(mesh.vertices)
    positions = fetch_data(mesh.vertices, "undeformed_co", (np.float32, 3), vertex_count)
    sanitize_blender_data(positions)
    return positions


def build_vb3_values_from_actual_vb0_flow(mesh: bpy.types.Mesh, obj_name: str, flip_winding: bool):
    """
    Use EFMI VB0-style ordering:
    - build deduped vertex_ids from loop data
    - reorder POSITION by vertex_ids
    - _Skin => zero xyz
    """
    vertex_ids, dbg = build_loop_data_efmi_style(mesh, flip_winding)
    exported_vertex_count = len(vertex_ids)

    if is_skin_object(obj_name):
        values = np.full((exported_vertex_count, 3), 0.5, dtype=np.float32)
        dbg["source_desc"] = "_Skin => zeroed"
        return values, dbg

    positions = fetch_positions_undeformed(mesh)
    values = positions[vertex_ids].astype(np.float32, copy=False)
    dbg["source_desc"] = "VB0-style vertex_ids -> undeformed_co"
    return values, dbg


class VB3Baker_OT_set_skin(Operator):
    bl_idname = "vb3_baker.set_skin"
    bl_label = "Set Skin"
    bl_description = "Append _Skin to the names of selected mesh objects"
    bl_options = {'REGISTER', 'UNDO'}

    def execute(self, context):
        selected = [obj for obj in context.selected_objects if obj.type == 'MESH']
        if not selected:
            self.report({'WARNING'}, "No mesh objects selected.")
            return {'CANCELLED'}

        renamed = 0
        for obj in selected:
            if not is_skin_object(obj.name):
                obj.name += "_Skin"
                renamed += 1

        self.report({'INFO'}, f"Renamed {renamed} object(s).")
        return {'FINISHED'}


class VB3Baker_OT_bake(Operator):
    bl_idname = "vb3_baker.bake"
    bl_label = "Bake VB3.buf"
    bl_description = "Bake selected objects into Component?_VB3.buf using EFMI VB0-style exported vertex ordering"
    bl_options = {'REGISTER'}

    def execute(self, context):
        output_dir = bpy.path.abspath(context.scene.vb3_baker_output_dir).strip()
        if not output_dir:
            self.report({'ERROR'}, "Please set an Output folder first.")
            return {'CANCELLED'}

        try:
            os.makedirs(output_dir, exist_ok=True)
        except Exception as e:
            self.report({'ERROR'}, f"Failed to create output folder: {e}")
            return {'CANCELLED'}

        selected = [obj for obj in context.selected_objects if obj.type == 'MESH']
        if not selected:
            self.report({'WARNING'}, "No mesh objects selected.")
            return {'CANCELLED'}

        component_map = {}
        skipped = []

        for obj in selected:
            component_label, _component_num = extract_component_label(obj.name)
            if component_label is None:
                skipped.append(obj.name)
                continue
            component_map.setdefault(component_label, []).append(obj)

        if not component_map:
            self.report(
                {'ERROR'},
                'No selected mesh object contains a name like "Component 0", "Component 1", ...'
            )
            return {'CANCELLED'}

        written_files = []
        total_exported_vertices = 0
        info_lines = []

        for component_label, objects in sorted(component_map.items(), key=lambda kv: kv[0].lower()):
            file_path = os.path.join(output_dir, f"{component_label}_VB3.buf")
            objects = sorted(objects, key=lambda o: o.name.lower())

            try:
                with open(file_path, "wb") as f:
                    for obj in objects:
                        mesh = obj.data

                        values, dbg = build_vb3_values_from_actual_vb0_flow(
                            mesh=mesh,
                            obj_name=obj.name,
                            flip_winding=FLIP_WINDING,
                        )

                        # sample-compatible physical layout:
                        # xyz in first 12 bytes, trailing float 0.0 -> stride 16
                        padded = np.zeros((len(values), 4), dtype=np.float32)
                        padded[:, :3] = values
                        f.write(padded.tobytes())

                        total_exported_vertices += len(values)

                        info_lines.append(
                            f"{component_label}: {obj.name} -> exported {len(values)} vertices "
                            f"(from {dbg['loop_count']} loops), "
                            f"uv_layers={dbg['uv_layer_count']}, color_layers={dbg['color_layer_count']}, "
                            f"{dbg['source_desc']}, stride=16"
                        )

                written_files.append(file_path)

            except Exception as e:
                self.report({'ERROR'}, f'Failed baking "{component_label}": {e}')
                return {'CANCELLED'}

        msg = f"Wrote {len(written_files)} file(s), total exported vertices: {total_exported_vertices}, stride=16"
        if skipped:
            msg += f". Skipped {len(skipped)} object(s) without Component number: " + ", ".join(skipped[:5])
            if len(skipped) > 5:
                msg += ", ..."

        self.report({'INFO'}, msg)

        print("[VB3 Baker / EFMI VB0-style]")
        print(f"  flip_winding = {FLIP_WINDING}")
        print("  output stride = 16")
        print("  output record = float4(x, y, z, 0.0)")
        for line in info_lines:
            print("  " + line)

        return {'FINISHED'}


class VB3Baker_PT_panel(Panel):
    bl_label = "VB3 Baker"
    bl_idname = "VB3Baker_PT_panel"
    bl_space_type = 'VIEW_3D'
    bl_region_type = 'UI'
    bl_category = 'VB3 Baker'

    def draw(self, context):
        layout = self.layout
        scene = context.scene

        col = layout.column(align=True)
        col.prop(scene, "vb3_baker_output_dir", text="Output")
        col.separator()
        col.operator("vb3_baker.set_skin", text="Set Skin")
        col.operator("vb3_baker.bake", text="Bake VB3.buf")

        box = layout.box()
        box.label(text="Rules")
        box.label(text="• Uses EFMI VB0-style exported vertex ordering")
        box.label(text="• Non-_Skin: xyz from POSITION (undeformed_co)")
        box.label(text="• _Skin: xyz = 0,0,0")
        box.label(text="• Record layout: x, y, z, 0.0")
        box.label(text="• Record stride: 16 bytes")
        box.label(text="• Output: Component?_VB3.buf")
        box.label(text=f"• flip_winding = {FLIP_WINDING}")


classes = (
    VB3Baker_OT_set_skin,
    VB3Baker_OT_bake,
    VB3Baker_PT_panel,
)


def register():
    for cls in classes:
        bpy.utils.register_class(cls)

    bpy.types.Scene.vb3_baker_output_dir = StringProperty(
        name="Output",
        description="Folder where Component?_VB3.buf files will be written",
        subtype='DIR_PATH',
        default="//",
    )


def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)

    if hasattr(bpy.types.Scene, "vb3_baker_output_dir"):
        del bpy.types.Scene.vb3_baker_output_dir


if __name__ == "__main__":
    register()