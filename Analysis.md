# ****Research****

***

This project uses an octree as a spatial acceleration structure for shadow ray testing. The main goal is not yet exact triangle-level shadowing, but fast rejection of empty space so the renderer can evaluate shadows with less work per pixel. This is especially useful in a real-time renderer, because the shader casts shadow rays for many pixels every frame, and most of those rays only need to determine whether a node blocks the light path.

The current implementation uses node occupancy: if a ray intersects an occupied leaf node, the shader treats it as a shadow blocker. This fits the current “Minecraft-style” approach, where a leaf node is used as a coarse spatial unit rather than testing every triangle individually. The octree therefore acts as a lightweight visibility structure that can be used to measure performance before moving to more exact intersection logic.

# ****Implementation****


***


The compute shader reconstructs a world-space ray from the current pixel using the inverse view-projection matrix. It then traverses the octree in a stack-based manner, testing each node’s axis-aligned bounding box before deciding whether the node should be explored further. If a node is occupied, the shader treats that node as a hit and uses it as the shadow test result.

The current shadow pass casts a primary ray from the camera into the scene and, if that ray hits an occupied node, casts a secondary ray toward the light source. The shader can also sample several shadow rays across a light disk, which simulates soft shadows by checking multiple light directions per pixel.


````
bool octreeRayHit(vec3 rayOrigin, vec3 rayDir, float maxDist, out float hitT)
{
    if (maxDist <= 0.0)
        return false;

    int stack[128];
    int sp = 0;
    stack[sp++] = 0;

    while (sp > 0)
    {
        int idx = stack[--sp];
        GpuOctreeNode n = nodes[idx];

        float tBox;
        if (!rayAABB(rayOrigin, rayDir, n.bmin.xyz, n.bmax.xyz, tBox))
            continue;

        if (tBox > maxDist)
            continue;

        if (n.leaf == 1)
        {
            if (n.occupied == 1)
            {
                hitT = tBox;
                return true;
            }
            continue;
        }

        for (int i = 3; i >= 0; --i)
        {
            int c = n.childB[i];
            if (c >= 0 && sp < 128) stack[sp++] = c;
        }

        for (int i = 3; i >= 0; --i)
        {
            int c = n.childA[i];
            if (c >= 0 && sp < 128) stack[sp++] = c;
        }
    }

    return false;
}


float softShadow(vec3 hitPos, ivec2 pix)
{
    vec3 toLightCenter = uLightPos - hitPos;
    float lightDist = length(toLightCenter);
    if (lightDist <= 0.0001)
        return 1.0;

    vec3 lightDir = toLightCenter / lightDist;

    // Jittered seed per pixel + frame
    vec2 seed = hash2(vec2(pix) + vec2(float(uFrameIndex), float(uFrameIndex) * 13.0));

    vec3 tangent = pickPerpendicular(lightDir);
    vec3 bitangent = normalize(cross(lightDir, tangent));

    int samples = max(uShadowSamples, 1);
    int visible = 0;

    for (int i = 0; i < samples; ++i)
    {
        float a = (float(i) + seed.x) / float(samples);
        float b = fract(seed.y + float(i) * 0.61803398875);

        float r = sqrt(a) * uLightRadius;
        float theta = 6.28318530718 * b;

        vec2 disk = vec2(cos(theta), sin(theta)) * r;

        vec3 sampleLightPos = uLightPos + tangent * disk.x + bitangent * disk.y;
        vec3 toSample = sampleLightPos - hitPos;
        float distToSample = length(toSample);

        float maxShadowDist = min(distToSample - 0.001, uShadowDistance);
        if (maxShadowDist <= 0.0)
        {
            visible++;
            continue;
        }

        vec3 dirToSample = toSample / distToSample;

        float hitT;
        if (!octreeRayHit(hitPos + dirToSample * 0.001, dirToSample, maxShadowDist, hitT))
            visible++;
    }

    return float(visible) / float(samples);
}
````


# ****Benchmarking Tool****


***


CapFrameX is used as the benchmarking tool for this project. It captures frametimes and provides a comparison view where multiple records can be compared through bar charts and frametime/FPS graphs. The record list automatically picks up captures from the configured output directory, which makes it practical to run repeated tests and compare them afterwards.

The benchmark keeps the scene, camera position, resolution (except for the last benchmark), and object placement fixed. Only the following values are changed between runs:

shadow ray count (uShadowSamples)
shadow distance (uShadowDistance)
octree size / enabling

Each test case is captured separately in CapFrameX and renamed so the setting values are immediately visible in the comparison view.


# ****Test and Analysis****


***


The analysis compares the render-time cost of the raytracing shadow pass itself. The tests are intentionally limited to one scene setup with two objects, where one object receives shadows from the other. This keeps the benchmark focused on the effect of the shader parameters instead of introducing unrelated scene variation.

The first test compares different values of uShadowSamples. The expectation is that one shadow ray gives the best framerate, while higher sample counts increase cost because each pixel must evaluate more shadow directions.

The second test compares different uShadowDistance values. This checks whether shorter shadow ranges reduce traversal cost and improve frametime stability, especially in a scene where most relevant geometry is near the objects that actually interact with the light.

The third test compares different octree sizes. This is the structural performance test: smaller or larger nodes change how quickly the traversal can reject empty space and how often occupied nodes are reached. The result should show whether the chosen octree granularity is a good fit for this scene.

The last test compares a variety of tests, that may be interesting. The tests will include enabled / disabled octree, comprasion of CPU vs GPU bounded tracings and different resolutions.

CapFrameX is then used to compare the captures directly. The comparison should be read primarily through average FPS, average frametime, and frametime spikes. A lower frametime means better performance, while fewer spikes mean more stable rendering.

# ****Conclusion****


***

To be done

