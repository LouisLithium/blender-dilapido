/* SPDX-FileCopyrightText: 2019-2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

[[node]]
void input_normal_displaced(float3 &outnormal)
{
#ifdef MAT_DISPLACEMENT_BUMP
  outnormal = g_data.N;
#else
  outnormal = g_data.Ni;
#endif
}

[[node]]
void input_normal_original(float3 &outnormal)
{
  outnormal = g_data.Ni;
}

[[node]]
void node_normal_map(
    float4 tangent, float strength, float3 texnormal, float3 input_normal, float3 &outnormal)
{
  if (all(equal(tangent, float4(0.0f, 0.0f, 0.0f, 1.0f)))) {
    outnormal = input_normal;
    return;
  }
  tangent *= (FrontFacing ? 1.0f : -1.0f);
  float3 B = tangent.w * cross(input_normal, tangent.xyz);
  B *= (object_infos_get().flag & OBJECT_NEGATIVE_SCALE) != 0 ? -1.0f : 1.0f;

  /* Apply strength here instead of in node_normal_map_mix for tangent space. */
  texnormal.xy *= strength;
  texnormal.z = mix(1.0f, texnormal.z, saturate(strength));

  outnormal = texnormal.x * tangent.xyz + texnormal.y * B + texnormal.z * input_normal;
  outnormal = normalize(outnormal);
}

/* BC5 normal maps are marked with a negative blue channel by the texture
 * sampling node. Reconstruct the encoded Z before the normal-space mapping. */
void decode_bc5_normal(float3 &color)
{
  if (color.z > 0.0f) {
    return;
  }
  /* Black padding / unused UV space is not a two-channel normal. */
  if (color.x <= 1e-5f && color.y <= 1e-5f) {
    return;
  }
  const float2 xy = color.xy * 2.0f - 1.0f;
  const float z = sqrt(max(0.0f, 1.0f - dot(xy, xy)));
  color.z = z * 0.5f + 0.5f;
}

[[node]]
void color_to_normal_new_shading(float3 color, float3 &normal)
{
  decode_bc5_normal(color);
  normal = float3(2.0f) * color - float3(1.0f);
}

[[node]]
void color_to_blender_normal_new_shading(float3 color, float3 &normal)
{
  decode_bc5_normal(color);
  normal = float3(2.0f, -2.0f, -2.0f) * color - float3(1.0f);
}

[[node]]
void color_invert_green_channel(float3 color, out float3 result)
{
  result = float3(color.x, -color.y, color.z);
}

[[node]]
void node_normal_map_mix(float strength, float3 newnormal, float3 &outnormal)
{
  outnormal = normalize(mix(g_data.N, newnormal, max(0.0f, strength)));
}
