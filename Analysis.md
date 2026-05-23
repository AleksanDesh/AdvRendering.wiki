# ****Research****

***

Ray tracing for shadows is the process of shooting a visibility ray from a shaded point toward a light source and checking whether geometry blocks that path. In game engines, this is used for hard shadows when one ray is enough to decide “lit” versus “occluded,” and for soft shadows when multiple samples or approximations are used to estimate a penumbra. Recent work in real-time rendering and game-focused systems shows that ray-traced shadows are especially valuable when engines need physically grounded visibility, dynamic geometry, and shadow behavior that remains stable under changing scenes.

The main strength of ray-traced shadows is geometric correctness. Instead of approximating occlusion through a shadow map, the engine tests the actual scene geometry along the light path, which is why modern hybrid renderers can describe ray-traced hard shadows as direct-illumination occlusion and then refine them with edge softening or indirect-occlusion reconstruction. Tan et al. (2024) use that exact framing in a distributed hybrid rendering system for game and metaverse applications, while Tan et al. (2022) show that ray tracing can also be combined with approximate signed-distance representations to produce soft shadow penumbras at interactive rates.

Its usefulness in engines is practical, not just visual. Ray-traced shadows are attractive when the scene changes frequently, when objects move in complex ways, or when the engine already has a ray-tracing-capable pipeline and wants to avoid the maintenance cost of multiple special-case shadow techniques. Min et al. (2020) demonstrate this direction by mapping octree leaf voxels to axis-aligned bounding boxes and using GPU ray shooting to accelerate occupancy queries, reporting more than three orders of magnitude speedup over a CPU octree baseline. That is a strong indicator that visibility-style queries are a good fit for GPU acceleration, especially when the data are already spatially hierarchical.

The main complexity is that ray-traced shadows are not “free” just because they are accurate. Ray tracing pipelines spend a large share of their time in acceleration-structure traversal, and that traversal is memory-sensitive and difficult to keep coherent across many rays. Demoullin et al. (2019) note that traversal consumes a significant portion of ray-tracing rendering time and that redundant traversals are common, while Tozlu et al. (2026) describe BVH traversal as a memory-bound bottleneck in modern ray tracing. In engine terms, this means the cost is dominated less by the math of ray-box tests and more by how efficiently the engine organizes geometry, batches rays, and feeds the hardware.

A useful first-order complexity model is the following. Let P be the number of shaded pixels, L the number of shadow-casting lights evaluated per pixel, S the number of shadow samples per light, and N the number of primitives or tree nodes in the acceleration structure. For a balanced hierarchy, one shadow query is typically modeled as O(log N + k) on average, where k is the small number of candidate leaf/primitive tests needed after traversal; therefore a frame with ray-traced shadows is often approximated as O(P · L · S · (log N + k)). In the worst case, when traversal becomes poorly selective or the scene defeats the hierarchy, the cost can degrade toward O(P · L · S · N). This is why soft shadows are more expensive than hard shadows: they increase S, sometimes by a lot, because the engine has to integrate over an area light or otherwise estimate a penumbra rather than do a single binary occlusion test. The same reasoning also explains why real-time systems often trade exactness for sampling reuse, denoising, or approximate shadow representations.

That tradeoff is visible in recent research. Jung et al. (2020) show that even in a specialized setting, fast soft shadows require algorithmic structure such as dynamic programming and mipmapped minima to stay real-time. Tan et al. (2024) further show that realistic shadows in interactive applications may be delivered as part of a hybrid pipeline, rather than as a pure brute-force ray-tracing solution. The pattern is consistent: ray tracing gives the engine the most faithful shadow visibility, but usable performance depends on hierarchy design, traversal efficiency, and how aggressively the engine reduces the number of rays that must be traced.

For game engines, the architectural implication is clear. Ray-traced shadows belong in a renderer that can already handle spatial data structures, buffer uploads, and highly parallel work distribution. They are most compelling when the scene is dynamic enough that precomputed shadows are insufficient, but structured enough that a BVH, octree, or similar hierarchy can prune most of the scene quickly. The feature is therefore not simply a visual upgrade; it is an engine-system choice that shifts work from approximation-heavy shadow techniques to a more exact visibility test whose performance depends on traversal quality, ray coherence, and the cost of synchronization between CPU scene updates and GPU execution.

Demoullin, F., Gubran, A., & Aamodt, T. (2019). Hash-based ray path prediction: Skipping BVH traversal computation by exploiting ray locality. 
https://arxiv.org/abs/1910.01304

Jung, D., Schrempp, F., & Son, S. (2020). Optimally fast soft shadows on curved terrain with dynamic programming and maximum mipmaps. 
https://arxiv.org/abs/2005.06671

Min, H., Han, K. M., & Kim, Y. J. (2020). Accelerating probabilistic volumetric mapping using ray-tracing graphics hardware. 
https://arxiv.org/abs/2011.10348

Tan, Y. W., Chua, N., Koh, C., & Bhojan, A. (2022). RTSDF: Real-time signed distance fields for soft shadow approximation in games. 
https://arxiv.org/abs/2210.06160?utm_source=chatgpt.com

Tan, Y. W., Low, S. E., Chow, J., Teo, J., & Bhojan, A. (2024). DHR+S: Distributed hybrid rendering with realistic real-time shadows for interactive thin client metaverse and game applications.
https://arxiv.org/abs/2406.06963?utm_source=chatgpt.com

Tozlu, Y. S., Naithani, A., & Zhou, H. (2026). TTP: A hardware-efficient design for precise prefetching in ray tracing. 
https://arxiv.org/abs/2605.16253?utm_source=chatgpt.com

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

My benchmark keeps the scene, camera position, resolution, and object placement fixed. Only the following values are changed between runs, using my self-made benchmark tool:

shadow ray count (uShadowSamples)
octree size / enabling

Each test case is captured separately in CapFrameX and renamed so the setting values are immediately visible in the comparison view.


# ****Test and Analysis****


***


The analysis compares the render-time cost of the raytracing shadow pass itself. The tests are intentionally limited to one scene setup with two objects, where one object receives shadows from the other. This keeps the benchmark focused on the effect of the shader parameters instead of introducing unrelated scene variation. All tests are conducted in 1920 x 1080 resolution.

The first test compares different values of uShadowSamples. The expectation is that one shadow ray gives the best framerate, while higher sample counts increase cost because each pixel must evaluate more shadow directions. Octree is used as an acceleration structure with this settings: Octree(128, 8, lineShaderProgram); where 128 is the size of the octree, and 8 is the minimal size.

The second test compares different octree sizes. This is the structural performance test: smaller or larger nodes change how quickly the traversal can reject empty space and how often occupied nodes are reached. The result should show whether the chosen octree granularity is a good fit for this scene. For this test 4 ray samples are going to be used. The tests will include enabled / disabled octree.

CapFrameX is then used to compare the captures directly. The comparison should be read primarily through median FPS, and frametime. A lower frametime means better performance, while fewer spikes mean more stable rendering.


## Baseline
Figure 0: In this scenario the engine renders a scene with and without the implemented feature and octree.
<img width="1061" height="609" alt="image" src="https://github.com/user-attachments/assets/9169297d-f7b5-4678-8012-3778cb822e5b" />
In the first case, the scene is rendered without the implemented features. The second case is the baseline for the feature, using 4 rays, and octree with values (128, 8, lineShaderProgram). The last version has no accelerating structure enabled.


## uShadowSamples comparison. 

Figure 1: In this test case 1, 2, 4, 8, 12 shadow rays were compared by performance from far away.
<img width="786" height="755" alt="image" src="https://github.com/user-attachments/assets/2cea4153-f6b7-41f2-9a6c-159793e9bd4c" />

Figure 1 shows the result of comparing 1, 2, 4, 8, and 12 shadow rays in the far-distance test case. The chart indicates that increasing the number of shadow samples reduces performance, but also improves stability. The 1-sample and 2-sample variants reach the highest average FPS, but the 2-sample case also shows a notably poor minimum FPS, which suggests less consistent frametime behavior. The 4-sample configuration provides the best balance between performance and stability: it keeps the median FPS close to the lower-sample cases while avoiding the larger frametime fluctuations seen in the 2-sample test. The 8-sample and 12-sample variants produce more stable shadow evaluation, but their lower FPS makes them less suitable for real-time use. For this reason, 4 shadow samples is the best overall choice for the current implementation, since it gives a good compromise between visual quality and runtime cost.

Figure 2: In this test case 1, 2, 4, 8, 12 shadow rays were compared by performance from very close distance.
<img width="765" height="732" alt="image" src="https://github.com/user-attachments/assets/d737c973-030e-41b5-b7de-f7aad948d0a2" />

Figure 2 shows the same shadow-sampling test as before, but from an extremely close camera position where the shadow-receiving object covers most of the screen. In this case, the cost increases sharply because many more pixels belong to the shaded object, so the shader has to launch shadow rays for a much larger portion of the frame. Since the ray count is applied per pixel, the total amount of work grows directly with screen coverage, which explains why the close-up benchmark is much slower than the far-distance test even though the scene setup is otherwise unchanged.
The 1-sample version gives the best performance by a clear margin, with the highest median FPS and the best overall frametime behavior. The 2-sample variant is already noticeably slower, while 4, 8, and 12 samples reduce performance to a level that is no longer suitable for real-time use in this close-up case. This shows that sample count has a much stronger impact when the shaded object occupies most of the frame, because the number of shadow rays per frame becomes much larger.


## octree comparison.

Figure 3: Test case with octree enabled and disabled, with 4 ray samples. 

<img width="1297" height="609" alt="image" src="https://github.com/user-attachments/assets/5f64f521-b3bf-4144-a98e-8b6b93d92cd7" />

Figure 3 shows the result of comparing the ray-tracing shadow test with the octree enabled and disabled using 4 ray samples. The FPS results indicate a very large performance difference between the two configurations. With the octree enabled, the test reaches 61.5 median FPS, 64.1 max FPS, and 28.7 min FPS, while the version without the octree stays at only 2.8 median FPS, 2.8 max FPS, and 2.5 min FPS. This shows that the octree is highly effective in reducing the amount of ray-intersection work, and that without spatial acceleration the shadow-ray cost becomes too high for practical real-time rendering. In this test case, the octree version is clearly the better choice because it preserves usable frame rates while keeping the ray-tracing shadow feature active.

Frame-time difference between two frames with octree enabled and disabled, shows the frametime-difference behavior for the same test. With the octree enabled, the frame-time difference remains relatively controlled, and values above 2 ms appear only after about 99% of the run. Without the octree, the frametime grows much sooner and becomes significantly worse over time: it reaches 2+ ms at around 80%, 8+ ms at 93%, and 12+ ms at 97%. This means that the no-octree version is not only much slower overall, but also becomes increasingly unstable as the test progresses. The octree therefore improves both performance and frametime consistency, which makes it the stronger approach for ray-traced shadows in this implementation.


Figure 4: Different octree leaf node size comparison:
<img width="1066" height="756" alt="image" src="https://github.com/user-attachments/assets/ba5fc2c3-cbaa-457b-a607-b9b7dbc86f95" />

Figure 4 compares different octree sizes while keeping the shadow sample count fixed at 4. The results show a clear and stable performance improvement as the octree becomes larger. The smallest octree size has the lowest median FPS and the least consistent frametime distribution, while the larger sizes perform noticeably better. The 8 and 16 size variants are especially efficient, with the 16 size configuration reaching the highest FPS and the most stable frametimes overall.

This behavior is expected in the current shadow-tracing implementation, because each leaf node is treated as a blocking volume. A finer octree increases traversal cost and creates more work per shadow ray, while a coarser octree reduces the number of nodes that have to be checked. In this scene, the larger octree sizes therefore provide the best balance between performance and the current block-based shadow representation.


# ****Conclusion****


***

This project shows that ray-traced shadows are a practical fit for a real-time engine when they are combined with a spatial acceleration structure and a controllable sampling strategy. The implementation proved that the octree is the key performance feature: with octree traversal enabled, the shadow pass remains usable in real time, while disabling the octree makes the cost of visibility testing far too expensive. The benchmark also showed that shadow quality and performance are strongly affected by both the number of shadow rays and the screen coverage of the shaded object. In the far-distance test case, 4 shadow samples gave the best balance between image stability and framerate, while the close-distance test case demonstrated that the same sampling settings become much more expensive when the shadowed object occupies most of the frame.

The octree size tests further showed that coarser leaf granularity can improve performance in the current block-based shadow model, because fewer nodes must be traversed per ray. Since the current system treats occupied leaf nodes as the shadowing unit, the measured results reflect the cost of hierarchical visibility testing rather than exact triangle-level shadowing. Overall, the tests confirm that the current approach is effective as a lightweight real-time shadow system, especially for dynamic scenes where precomputed shadow techniques are less suitable, but BVH would increase this further.

One important limitation is that the shadow pass is currently rendered at the same resolution as the scene, which in the benchmark was 1920 × 1080. This keeps shadow detail consistent, but it also means that the cost scales directly with full-resolution pixel coverage. A clear next optimization would be to render the shadow result at a lower internal resolution and upscale it afterward. This will result in much more noise, therefore the approach would benefit significantly from a post-process blurring shader applied to the shadow image. That would reduce the number of shadow rays traced per frame while preserving most of the visible shadow structure, making the system more suitable for higher-performance real-time use. 


