#include "SharcCommon.h"

NRI_RESOURCE( RaytracingAccelerationStructure, gWorldTlas, t, 0, SET_ROOT );
NRI_RESOURCE( RaytracingAccelerationStructure, gLightTlas, t, 1, SET_ROOT );
NRI_RESOURCE( StructuredBuffer<InstanceData>, gIn_InstanceData, t, 2, SET_ROOT );
NRI_RESOURCE( StructuredBuffer<PrimitiveData>, gIn_PrimitiveData, t, 3, SET_ROOT );

NRI_RESOURCE( Texture2D<uint3>, gIn_ScramblingRanking4, t, 0, SET_RAY_TRACING );
NRI_RESOURCE( Texture2D<uint3>, gIn_ScramblingRanking8, t, 1, SET_RAY_TRACING );
NRI_RESOURCE( Texture2D<uint3>, gIn_ScramblingRanking32, t, 2, SET_RAY_TRACING );
NRI_RESOURCE( Texture2D<uint4>, gIn_Sobol, t, 3, SET_RAY_TRACING );
NRI_RESOURCE( Texture2D<float4>, gIn_Textures[], t, 4, SET_RAY_TRACING );

NRI_RESOURCE( RWStructuredBuffer<uint64_t>, gInOut_SharcHashEntriesBuffer, u, 0, SET_GLOBAL );
NRI_RESOURCE( RWStructuredBuffer<SharcAccumulationData>, gInOut_SharcAccumulated, u, 1, SET_GLOBAL );
NRI_RESOURCE( RWStructuredBuffer<SharcPackedData>, gInOut_SharcResolved, u, 2, SET_GLOBAL );

#if( RTXCR_INTEGRATION == 1 )

#include "HairFarFieldBCSDF.hlsli"
#include "SubsurfaceScattering.hlsli"

#endif

//==========================================
// GEOMETRY
//==========================================

struct GeometryProps
{
    float3 X;
    float3 Xprev;
    float3 V;
    float4 T;
    float3 N;
    float2 uv;
    float mip;
    float hitT;
    float curvature;
    uint textureOffsetAndFlags;
    uint instanceIndex;

    bool Has( uint flag )
    { return ( textureOffsetAndFlags & ( flag << FLAG_FIRST_BIT ) ) != 0; }

    uint GetBaseTexture( )
    { return textureOffsetAndFlags & NON_FLAG_MASK; }

    float3 GetForcedEmissionColor( )
    { return ( ( textureOffsetAndFlags >> 2 ) & 0x1 ) ? float3( 1.0, 0.0, 0.0 ) : float3( 0.0, 1.0, 0.0 ); }

    bool IsMiss( )
    { return hitT == INF; }
};

float3 GetXoffset( float3 X, float3 offsetDir, float amount = PT_BOUNCE_RAY_OFFSET )
{
    float viewZ = Geometry::AffineTransform( gWorldToView, X ).z;
    amount *= gUnproject * lerp( abs( viewZ ), 1.0, abs( gOrthoMode ) );

    return X + offsetDir * ( amount + 0.000001 ); // always keep a bare minimum
}

float3 GetMotion( float3 X, float3 Xprev )
{
    float3 motion = Xprev - X;

    float viewZ = Geometry::AffineTransform( gWorldToView, X ).z;
    float2 sampleUv = Geometry::GetScreenUv( gWorldToClip, X );

    float viewZprev = Geometry::AffineTransform( gWorldToViewPrev, Xprev ).z;

    // Reject projections on or behind the previous camera plane
    float2 sampleUvPrev = 2.0; // outside the previous frame, so history is rejected
    float w = Geometry::ProjectiveTransform( gWorldToClipPrev, Xprev ).w;
    if( w > 0.0 )
        sampleUvPrev = Geometry::GetScreenUv( gWorldToClipPrev, Xprev );

    // IMPORTANT: scaling to "pixel" unit significantly improves utilization of FP16
    motion.xy = ( sampleUvPrev - sampleUv ) * gRectSize;

    // IMPORTANT: 2.5D motion is preferred over 3D motion due to imprecision issues caused by FP16 rounding negative effects
    motion.z = viewZprev - viewZ;

    return clamp( motion, -FP16_MAX, FP16_MAX );
}

float ApplyThinLensEquation( float hitDist, float curvature )
{
    return hitDist / ( 2.0 * curvature * hitDist + 1.0 );
}

//==========================================
// HAIR
//==========================================

#if( RTXCR_INTEGRATION == 1 )

RTXCR_HairMaterialInteractionBcsdf Hair_GetMaterial( )
{
    RTXCR_HairMaterialData hairMaterialData = ( RTXCR_HairMaterialData )0;

    // Material
    hairMaterialData.longitudinalRoughness = gHairBetas.x;
    hairMaterialData.cuticleAngleInDegrees = 3.0;
    hairMaterialData.baseColor = gHairBaseColor.xyz;
    hairMaterialData.azimuthalRoughness = gHairBetas.y;
    hairMaterialData.absorptionModel = RTXCR_HairAbsorptionModel_Color;

    // Misc
    hairMaterialData.ior = 1.4;
    hairMaterialData.eta = 1.0 / hairMaterialData.ior;
    hairMaterialData.fresnelApproximation = 1;

    const float3 diffuseTint = gHairBaseColor.xyz;
    const float diffuseWeight = 0.2;

    return RTXCR_CreateHairMaterialInteractionBcsdf( hairMaterialData, diffuseTint, diffuseWeight, hairMaterialData.longitudinalRoughness );
}

RTXCR_HairInteractionSurface Hair_GetSurface( float3 Vlocal )
{
    RTXCR_HairInteractionSurface hairInteractionSurface;
    hairInteractionSurface.incidentRayDirection = Vlocal;
    hairInteractionSurface.shadingNormal = float3( 0, 0, 1 );
    hairInteractionSurface.tangent = float3( 1, 0, 0 );

    return hairInteractionSurface;
}

#endif

float3x3 GetHairBasis( float3 N, float3 T )
{
    float3 B = cross( N, T );

    return float3x3( T, B, N );
}

//==========================================
// MATERIAL
//==========================================

struct MaterialProps
{
    float3 Lemi;
    float3 N;
    float3 T;
    float3 baseColor;
    float roughness;
    float metalness;
    float curvature;
};

float3 GetSamplingCoords( uint textureIndex, float2 uv, float mip, int mode )
{
    float2 texSize;
    gIn_Textures[ NonUniformResourceIndex( textureIndex ) ].GetDimensions( texSize.x, texSize.y ); // TODO: if I only had it as a constant...

    // Recalculate for the current texture
    float mipNum = log2( max( texSize.x, texSize.y ) );
    mip += mipNum - MAX_MIP_LEVEL;
    if( mode == MIP_VISIBILITY )
    {
        // We must avoid using lower mips because it can lead to significant increase in AHS invocations. Mips lower than 128x128 are skipped!
        mip = min( mip, mipNum - 7.0 );
    }
    else
        mip += gMipBias * ( mode == MIP_LESS_SHARP ? 0.5 : 1.0 );
    mip = clamp( mip, 0.0, mipNum - 1.0 );

    return float3( uv, mip );
}

MaterialProps GetMaterialProps( GeometryProps geometryProps, compiletime bool usePrevEmission = false )
{
    MaterialProps props = ( MaterialProps )0;

    // Fast path for miss and hair
    [branch]
    if( geometryProps.IsMiss( ) )
    {
        props.Lemi = GetSkyIntensity( -geometryProps.V );

        return props;
    }
#if( RTXCR_INTEGRATION == 1 )
    else if( geometryProps.Has( FLAG_HAIR ) )
    {
        props.N = geometryProps.N;
        props.T = geometryProps.T.xyz;
        props.baseColor = gHairBaseColor.xyz * 0.25; // TODO: still not the best match in terms of energy
        props.roughness = gHairBetas.x;
        props.curvature = geometryProps.curvature;
        props.metalness = 1.0; // no diffuse lobe for hair

        return props;
    }
#endif

    uint baseTexture = geometryProps.GetBaseTexture( );
    InstanceData instanceData = gIn_InstanceData[ geometryProps.instanceIndex ];

#if( USE_CAMERA_ATTACHED_REFLECTION_TEST == 1 )
    // Override cube material
    if( !geometryProps.Has( FLAG_STATIC ) )
        baseTexture = 224;
#endif

    // Base color
    float3 coords = GetSamplingCoords( baseTexture, geometryProps.uv, geometryProps.mip, MIP_SHARP );
    float4 color = gIn_Textures[ NonUniformResourceIndex( baseTexture ) ].SampleLevel( gLinearMipmapLinearSampler, coords.xy, coords.z );
    color.xyz *= instanceData.baseColorAndMetalnessScale.xyz;
    color.xyz *= geometryProps.Has( FLAG_TRANSPARENT ) ? 1.0 : Math::PositiveRcp( color.w ); // Correct handling of BC1 with pre-multiplied alpha
    float3 baseColor = saturate( color.xyz );

    // Roughness and metalness
    coords = GetSamplingCoords( baseTexture + 1, geometryProps.uv, geometryProps.mip, MIP_SHARP );
    float3 materialProps = gIn_Textures[ NonUniformResourceIndex( baseTexture + 1 ) ].SampleLevel( gLinearMipmapLinearSampler, coords.xy, coords.z ).xyz;
    float roughness = saturate( materialProps.y * instanceData.emissionAndRoughnessScale.w );
    float metalness = saturate( materialProps.z * instanceData.baseColorAndMetalnessScale.w );

    // Normal
    coords = GetSamplingCoords( baseTexture + 2, geometryProps.uv * instanceData.normalUvScale, geometryProps.mip, MIP_LESS_SHARP );
    float2 packedNormal = gIn_Textures[ NonUniformResourceIndex( baseTexture + 2 ) ].SampleLevel( gLinearMipmapLinearSampler, coords.xy, coords.z ).xy;
    float3 N = gUseNormalMap ? Geometry::TransformLocalNormal( packedNormal, geometryProps.T, geometryProps.N ) : geometryProps.N;
    float3 T = geometryProps.T.xyz;

    float3 Nlocal = Geometry::UnpackLocalNormal( packedNormal );
    Nlocal.xy *= float( gUseNormalMap );

    // Estimate curvature
    float viewZ = Geometry::AffineTransform( gWorldToView, geometryProps.X ).z;
    float pixelSize = gUnproject * lerp( abs( viewZ ), 1.0, abs( gOrthoMode ) );
    float localCurvature = length( Nlocal.xy ) / pixelSize;

    // Emission
    float3 Lemi = 0.0;
#if( USE_WHITE_FURNACE == 0 )
    [branch]
    if( any( instanceData.emissionAndRoughnessScale.xyz != 0.0 ) )
    {
        coords = GetSamplingCoords( baseTexture + 3, geometryProps.uv, geometryProps.mip, MIP_VISIBILITY );
        Lemi = gIn_Textures[ NonUniformResourceIndex( baseTexture + 3 ) ].SampleLevel( gLinearMipmapLinearSampler, coords.xy, coords.z ).xyz;
        Lemi *= instanceData.emissionAndRoughnessScale.xyz;
        Lemi *= ( baseColor + 0.01 ) / ( max( baseColor, max( baseColor, baseColor ) ) + 0.01 );
    }

    [flatten]
    if( geometryProps.Has( FLAG_FORCED_EMISSION ) )
    {
        Lemi = geometryProps.GetForcedEmissionColor( );
        Lemi *= usePrevEmission ? gEmissionIntensitiesPrev.y : gEmissionIntensities.y;

        baseColor = 0.0;
    }
    else
        Lemi *= usePrevEmission ? gEmissionIntensitiesPrev.x : gEmissionIntensities.x;
#endif

    // Material overrides
    [flatten]
    if( gForcedMaterial == MATERIAL_GYPSUM )
    {
        roughness = 1.0;
        baseColor = 0.5;
        metalness = 0.0;
    }
    else if( gForcedMaterial == MATERIAL_COBALT )
    {
        roughness = pow( saturate( baseColor.x * baseColor.y * baseColor.z ), 0.33333 );
        baseColor = float3( 0.672411, 0.637331, 0.585456 );
        metalness = 1.0;

        #if( USE_ANOTHER_COBALT == 1 )
            roughness = pow( saturate( roughness - 0.1 ), 0.25 ) * 0.3 + 0.07;
        #endif
    }

    metalness = gMetalnessOverride == 0.0 ? metalness : gMetalnessOverride;
    roughness = gRoughnessOverride == 0.0 ? roughness : gRoughnessOverride;

    #if( USE_PUDDLES == 1 )
        roughness *= Math::SmoothStep( 0.6, 0.8, length( frac( geometryProps.uv ) * 2.0 - 1.0 ) );
    #endif

    #if( USE_RANDOMIZED_ROUGHNESS == 1 )
        float2 noise = ( frac( sin( dot( geometryProps.uv, float2( 12.9898, 78.233 ) * 2.0 ) ) * 43758.5453 ) );
        float noise01 = abs( noise.x + noise.y ) * 0.5;
        roughness *= 1.0 + ( noise01 * 2.0 - 1.0 ) * 0.25;
    #endif

    roughness = saturate( roughness );
    metalness = saturate( metalness );

    // Transform to diffuse material if emission is here
    float emissionLevel = Color::Luminance( Lemi );
    emissionLevel = saturate( emissionLevel * 50.0 );

    metalness = lerp( metalness, 0.0, emissionLevel );
    roughness = lerp( roughness, 1.0, emissionLevel );

#if( USE_WHITE_FURNACE == 1 )
    // Grid instance IDs follow the CPU layout: X-major, Y-minor
    uint instanceID = geometryProps.instanceIndex - gMaterialGridInstanceOffset;
    [flatten]
    if( gMaterialGridInstanceOffset != 0xFFFFFFFF && instanceID < ( MATERIAL_GRID_DIM * MATERIAL_GRID_DIM ) )
    {
        roughness = float( instanceID / MATERIAL_GRID_DIM ) / float( MATERIAL_GRID_DIM - 1 );
        metalness = float( instanceID % MATERIAL_GRID_DIM ) / float( MATERIAL_GRID_DIM - 1 );
    }

    baseColor = 1.0;
#endif

    // TODO: roughness AA

    // Output
    props.Lemi = Lemi;
    props.N = N;
    props.T = T;
    props.baseColor = baseColor;
    props.roughness = roughness;
    props.metalness = metalness;
    props.curvature = geometryProps.curvature + localCurvature;

    return props;
}

// Full-lobe directional albedo of correlated Smith GGX with Fresnel = 1.
// Rational fit to numerical integration over roughness and NoV, including grazing angles
float GetGgxDirectionalAlbedo( float roughness, float NoV )
{
    float a = saturate( roughness * roughness );
    NoV = saturate( NoV );

    float P0 = 0.118279716 + NoV * ( -0.0734542982 + NoV * ( -1.23538709 + NoV * ( 2.68416424 + NoV * -1.53020219 ) ) );
    float P1 = 0.521229221 + NoV * ( 4.07235657 + NoV * ( -9.42805642 + NoV * 6.1811558 ) );
    float P2 = -1.09054096 + NoV * ( 3.11982197 + NoV * -3.06561452 );
    float P3 = 3.69325704 + NoV * 3.16781228;
    float P4 = -1.61330299;
    float P = P0 + a * ( P1 + a * ( P2 + a * ( P3 + a * P4 ) ) );

    float Q0 = NoV * ( -1.03743405 + NoV * ( -2.81118631 + NoV * ( -0.951232433 + NoV * 3.30048115 ) ) );
    float Q1 = 1.03497508 + NoV * ( 11.8604721 + NoV * ( -2.80723625 + NoV * -3.39815293 ) );
    float Q2 = -2.94789186 + NoV * ( -7.33046764 + NoV * 6.04505656 );
    float Q3 = 3.98680103 + NoV * 3.76197424;
    float Q4 = -1.76042778;
    float Q = Q0 + a * ( Q1 + a * ( Q2 + a * ( Q3 + a * Q4 ) ) );

    return saturate( 1.0 - a * NoV * P * Math::PositiveRcp( NoV * NoV + a * Q ) );
}

float3 GetSpecularEnergyCompensation( float3 baseColor, float metalness, float roughness, float NoV, float VoH )
{
    // Turquin's approximation: reuse the single-scattering lobe and its sampling PDF
    // https://blog.selfshadow.com/publications/turquin/ms_comp_final.pdf
    float E = GetGgxDirectionalAlbedo( roughness, NoV );

    // Compensate the dielectric and metal endpoints before interpolating by metalness
    float3 Fdielectric = BRDF::FresnelTerm( ML_RF0_DIELECTRICS.xxx, VoH );
    float3 Fmetal = BRDF::FresnelTerm( baseColor, VoH );
    float3 Fms = lerp( Fdielectric * ML_RF0_DIELECTRICS, Fmetal * baseColor, metalness );

    float3 Rf0 = lerp( ML_RF0_DIELECTRICS, baseColor, metalness );
    float3 F = BRDF::FresnelTerm( Rf0, VoH );

    return 1.0 + Fms * Math::PositiveRcp( F ) * ( Math::PositiveRcp( E ) - 1.0 );
}

// Taken out from NRD
float GetSpecMagicCurve( float roughness )
{
    float f = 1.0 - exp2( -200.0 * roughness * roughness );
    f *= Math::Pow01( roughness, 0.5 );

    return f;
}

// Material de-modulation for NRD
void GetMaterialFactors( float3 N, float3 V, float3 albedo, float3 Rf0, float roughness, bool isHair, out float3 diffFactor, out float3 specFactor )
{
    NRD_MaterialFactors( N, V, albedo, Rf0, roughness, diffFactor, specFactor );

    // "material ID" is a must! Hair has modified normals needed for better denoising, thus material factors for "modulation" and "de-modulation" will be different without this modification
    if( isHair && NRD_NORMAL_ENCODING == NRD_NORMAL_ENCODING_R10G10B10A2_UNORM )
    {
        diffFactor = 1.0;
        specFactor = 1.0;
    }
}

// Material de-modulation for SHARC
float3 GetMaterialFactor( GeometryProps geometryProps, MaterialProps materialProps )
{
    float3 albedo, Rf0;
    BRDF::ConvertBaseColorMetalnessToAlbedoRf0( materialProps.baseColor, materialProps.metalness, albedo, Rf0 );

    float3 diffFactor, specFactor;
    NRD_MaterialFactors( materialProps.N, geometryProps.V, albedo, Rf0, materialProps.roughness, diffFactor, specFactor );

    return diffFactor + specFactor;
}

//==========================================
// SHARC
//==========================================

float3 GetGlobalPos( float3 X )
{
    return gCameraGlobalPos.xyz * gCameraGlobalPos.w + X;
}

SharcParameters GetSharcParameters( )
{
    SharcParameters sharcParams;
    sharcParams.hashGridParameters.cameraPosition = gCameraGlobalPos.xyz;
    sharcParams.hashGridParameters.sceneScale = SHARC_SCENE_SCALE;
    sharcParams.hashGridParameters.logarithmBase = SHARC_GRID_LOGARITHM_BASE;
    sharcParams.hashGridParameters.levelBias = SHARC_GRID_LEVEL_BIAS;
    sharcParams.hashGridData.capacity = SHARC_CAPACITY;
    sharcParams.hashGridData.hashEntriesBuffer = gInOut_SharcHashEntriesBuffer;
    sharcParams.radianceScale = SHARC_RADIANCE_SCALE;
    sharcParams.accumulationBuffer = gInOut_SharcAccumulated;
    sharcParams.resolvedBuffer = gInOut_SharcResolved;

    return sharcParams;
}

SharcHitData GetSharcHitData( GeometryProps geometryProps, MaterialProps materialProps, float3 materialDemodulation )
{
    SharcHitData sharcHitData;
    sharcHitData.positionWorld = GetGlobalPos( geometryProps.X );
    sharcHitData.materialDemodulation = materialDemodulation;
    sharcHitData.normalWorld = ( geometryProps.Has( FLAG_LEAF | FLAG_HAIR ) && USE_SHARC_THIN_NORMAL_MERGING ) ? float3( 0, 0, 1 ) : geometryProps.N;
    sharcHitData.emissive = materialProps.Lemi;

    return sharcHitData;
}

SharcHitData GetSharcHitData( GeometryProps geometryProps, MaterialProps materialProps )
{
    return GetSharcHitData( geometryProps, materialProps, GetMaterialFactor( geometryProps, materialProps ) );
}

float GetSharcVoxelSize( float3 X, HashGridParameters hashGridParameters )
{
    uint level = HashGridGetLevel( GetGlobalPos( X ), hashGridParameters );

    return HashGridGetVoxelSize( level, hashGridParameters );
}

float3 GetSharcJitter( float3 N, float voxelSize, float jitterAmount )
{
    float2 rndScaled = ImportanceSampling::Cosine::GetRay( Rng::Hash::GetFloat2( ) ).xy;
    rndScaled *= jitterAmount;
    rndScaled *= voxelSize;
    rndScaled *= 1.5;

    float3x3 mBasis = Geometry::GetBasis( N );

    return mBasis[ 0 ] * rndScaled.x + mBasis[ 1 ] * rndScaled.y;
}

bool TryGetSharcRadiance( SharcParameters sharcParams, GeometryProps geometryProps, MaterialProps materialProps, float3 jitter, out float3 radiance )
{
    SharcHitData sharcHitData = GetSharcHitData( geometryProps, materialProps );
    float3 Xglobal = sharcHitData.positionWorld;
    sharcHitData.positionWorld = Xglobal + jitter;

    // Try jittered position first...
    bool isFound = SharcGetCachedRadiance( sharcParams, sharcHitData, radiance, false );
    if( !isFound )
    {
        // ...if slipped out of the surface or mismatched normals, try non-jittered position
        sharcHitData.positionWorld = Xglobal;

        isFound = SharcGetCachedRadiance( sharcParams, sharcHitData, radiance, false );
    }

    return isFound;
}

//==========================================
// TRACER
//==========================================

bool IsDelta( MaterialProps materialProps )
{
    return materialProps.roughness < 0.041 // TODO: tweaked for kitchen
        && ( materialProps.metalness > 0.941 || Color::Luminance( materialProps.baseColor ) < 0.005 )
        && sqrt( abs( materialProps.curvature ) ) < 2.5;
}

float EstimateDiffuseProbability( GeometryProps geometryProps, MaterialProps materialProps )
{
    // IMPORTANT: can't be used for hair tracing, but applicable in other hair related calculations
    float3 albedo, Rf0;
    BRDF::ConvertBaseColorMetalnessToAlbedoRf0( materialProps.baseColor, materialProps.metalness, albedo, Rf0 );

    float NoV = abs( dot( materialProps.N, geometryProps.V ) );
    float3 Fenv = BRDF::EnvironmentTerm_Rtg( Rf0, NoV, materialProps.roughness );

    float lumSpec = Color::Luminance( Fenv );
    float lumDiff = Color::Luminance( albedo * ( 1.0 - Fenv ) );

    float diffProb = lumDiff / max( lumDiff + lumSpec, NRD_EPS );

    // Should not be there, but no diffuse for hair
    if( geometryProps.Has( FLAG_HAIR ) )
        diffProb = 0.0;

    [flatten]
    if( diffProb < PT_EVIL_TWIN_LOBE_TOLERANCE )
        return 0.0; // no diffuse materials are common ( metals )
    else if( diffProb > 1.0 - PT_EVIL_TWIN_LOBE_TOLERANCE )
        return 1.0; // no specular materials are uncommon ( broken material model? )

    return diffProb; // return unclamped ( clamp elsewhere if needed )
}

float GetClampedDiffuseProbability( GeometryProps geometryProps, MaterialProps materialProps, float minProbability = 0.25 )
{
    float diffuseProbability = EstimateDiffuseProbability( geometryProps, materialProps );

    // Clamp probability to a sane range for all bounces to reduce noise and convergence time
    return float( diffuseProbability != 0.0 ) * clamp( diffuseProbability, minProbability, 1.0 - minProbability );
}

void GetCameraRay( out float3 origin, out float3 direction, float2 sampleUv )
{
    // https://www.slideshare.net/TiagoAlexSousa/graphics-gems-from-cryengine-3-siggraph-2013 ( slides 23+ )

    // Pinhole ray
    float3 Xv = Geometry::ReconstructViewPosition( sampleUv, gCameraFrustum, gZsign, gOrthoMode );
    direction = normalize( Xv );

    // Aperture on the camera plane
    Xv.xy *= abs( gOrthoMode );
    Xv.z = 0.0;

    float2 rnd = Rng::Hash::GetFloat2( );
    rnd = ImportanceSampling::Cosine::GetRay( rnd ).xy;
    Xv.xy += rnd * gAperture;

    float3 Fv = direction * gFocalDistance; // z-plane
    #if 0
        Fv /= dot( vForward, direction ); // radius
    #endif

    origin = Geometry::AffineTransform( gViewToWorld, Xv );
    direction = gOrthoMode == 0.0 ? normalize( Geometry::RotateVector( gViewToWorld, Fv - Xv ) ) : -gViewDirection.xyz;
}

float GetCircleOfConfusion( float distance ) // diameter
{
    float F = gFocalLength; // focal lenght ( deducted from FOV )
    float A = gAperture; // aperture diameter
    float P = gFocalDistance; // focal distance

    return gOrthoMode == 0.0 ? abs( A * ( F * ( P - distance ) ) / ( distance * ( P - F ) ) ) : A;
}

float2 GetConeAngleFromAngularRadius( float mip, float tanConeAngle )
{
    // In any case, we are limited by the output resolution
    tanConeAngle = max( tanConeAngle, gTanPixelAngularRadius );

    return float2( mip, tanConeAngle );
}

float2 GetConeAngleFromRoughness( float mip, float roughness )
{
    float tanConeAngle = roughness * roughness * 0.05; // TODO: tweaked to be accurate and give perf boost

    return GetConeAngleFromAngularRadius( mip, tanConeAngle );
}

#define CheckNonOpaqueTriangle( rayQuery, mipAndCone ) \
    { \
        /* Instance */ \
        uint instanceIndex = rayQuery.CandidateInstanceID( ) + rayQuery.CandidateGeometryIndex( ); \
        InstanceData instanceData = gIn_InstanceData[ instanceIndex ]; \
        \
        /* Transform */ \
        float3x3 mObjectToWorld = ( float3x3 )rayQuery.CandidateObjectToWorld3x4( ); \
        float3x4 mOverloaded = float3x4( instanceData.mOverloadedMatrix0, instanceData.mOverloadedMatrix1, instanceData.mOverloadedMatrix2 ); \
        if( instanceData.textureOffsetAndFlags & ( FLAG_STATIC << FLAG_FIRST_BIT ) ) \
            mObjectToWorld = ( float3x3 )mOverloaded; \
        \
        float flip = Math::Sign( instanceData.scale ) * ( rayQuery.CandidateTriangleFrontFace( ) ? -1.0 : 1.0 ); \
        \
        /* Primitive */ \
        uint primitiveIndex = instanceData.primitiveOffset + rayQuery.CandidatePrimitiveIndex( ); \
        PrimitiveData primitiveData = gIn_PrimitiveData[ primitiveIndex ]; \
        \
        float worldArea = primitiveData.worldArea * instanceData.scale * instanceData.scale; \
        \
        /* Barycentrics */ \
        float3 barycentrics; \
        barycentrics.yz = rayQuery.CandidateTriangleBarycentrics( ); \
        barycentrics.x = 1.0 - barycentrics.y - barycentrics.z; \
        \
        /* Uv */ \
        float2 uv = barycentrics.x * primitiveData.uv0 + barycentrics.y * primitiveData.uv1 + barycentrics.z * primitiveData.uv2; \
        \
        /* Normal */ \
        float3 n0 = Packing::DecodeUnitVector( primitiveData.n0, true ); \
        float3 n1 = Packing::DecodeUnitVector( primitiveData.n1, true ); \
        float3 n2 = Packing::DecodeUnitVector( primitiveData.n2, true ); \
        \
        float3 N = barycentrics.x * n0 + barycentrics.y * n1 + barycentrics.z * n2; \
        N = Geometry::RotateVector( mObjectToWorld, N ); \
        N = normalize( N * flip ); \
        \
        /* Mip level */ \
        float NoRay = abs( dot( rayQuery.WorldRayDirection( ), N ) ); \
        float a = rayQuery.CandidateTriangleRayT( ); \
        a *= mipAndCone.y; \
        a *= Math::PositiveRcp( NoRay ); \
        a *= sqrt( primitiveData.uvArea / worldArea ); \
        \
        float mip = log2( a ); \
        mip += MAX_MIP_LEVEL; \
        mip = max( mip, 0.0 ); \
        mip += mipAndCone.x; \
        \
        /* Alpha test */ \
        uint baseTexture = ( instanceData.textureOffsetAndFlags & NON_FLAG_MASK ) + 0; \
        float3 coords = GetSamplingCoords( baseTexture, uv, mip, MIP_VISIBILITY ); \
        float alpha = gIn_Textures[ baseTexture ].SampleLevel( gLinearMipmapLinearSampler, coords.xy, coords.z ).w; \
        \
        if( alpha > 0.5 ) \
            rayQuery.CommitNonOpaqueTriangleHit( ); \
    }

float CastVisibilityRay_AnyHit( float3 origin, float3 direction, float Tmin, float Tmax, float2 mipAndCone, RaytracingAccelerationStructure accelerationStructure, uint instanceInclusionMask )
{
    RayDesc rayDesc;
    rayDesc.Origin = origin;
    rayDesc.Direction = direction;
    rayDesc.TMin = Tmin;
    rayDesc.TMax = Tmax;

    RayQuery< RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH > rayQuery;
    rayQuery.TraceRayInline( accelerationStructure, 0, instanceInclusionMask, rayDesc );

    while( rayQuery.Proceed( ) )
        CheckNonOpaqueTriangle( rayQuery, mipAndCone );

    return rayQuery.CommittedStatus( ) == COMMITTED_NOTHING ? INF : rayQuery.CommittedRayT( );
}

float CastVisibilityRay_ClosestHit( float3 origin, float3 direction, float Tmin, float Tmax, float2 mipAndCone, RaytracingAccelerationStructure accelerationStructure, uint instanceInclusionMask )
{
    RayDesc rayDesc;
    rayDesc.Origin = origin;
    rayDesc.Direction = direction;
    rayDesc.TMin = Tmin;
    rayDesc.TMax = Tmax;

    RayQuery< RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES > rayQuery;
    rayQuery.TraceRayInline( accelerationStructure, 0, instanceInclusionMask, rayDesc );

    while( rayQuery.Proceed( ) )
        CheckNonOpaqueTriangle( rayQuery, mipAndCone );

    return rayQuery.CommittedStatus( ) == COMMITTED_NOTHING ? INF : rayQuery.CommittedRayT( );
}

float2 CastLightRay_AnyHit( float3 origin, float3 direction, float Tmin, float Tmax, float2 mipAndCone, RaytracingAccelerationStructure accelerationStructure, uint instanceInclusionMask, float2 emissionIntensities )
{
    RayDesc rayDesc;
    rayDesc.Origin = origin;
    rayDesc.Direction = direction;
    rayDesc.TMin = Tmin;
    rayDesc.TMax = Tmax;

    // LightBVH treats emitters as one-sided, assuming correct triangle winding
    RayQuery< RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES | RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH | RAY_FLAG_CULL_BACK_FACING_TRIANGLES > rayQuery;
    rayQuery.TraceRayInline( accelerationStructure, 0, instanceInclusionMask, rayDesc );

    while( rayQuery.Proceed( ) )
        CheckNonOpaqueTriangle( rayQuery, mipAndCone );

    float lightIntensity = 0.0;
    float lightDistance = INF;

    if( rayQuery.CommittedStatus( ) != COMMITTED_NOTHING )
    {
        lightDistance = rayQuery.CommittedRayT( );

        uint instanceIndex = rayQuery.CommittedInstanceID( ) + rayQuery.CommittedGeometryIndex( );
        InstanceData instanceData = gIn_InstanceData[ instanceIndex ];

        bool isForcedEmission = ( instanceData.textureOffsetAndFlags & ( FLAG_FORCED_EMISSION << FLAG_FIRST_BIT ) ) != 0;
        lightIntensity = isForcedEmission ? emissionIntensities.y : emissionIntensities.x;
    }

    return float2( lightDistance, lightIntensity );
}

GeometryProps CastRay( float3 origin, float3 direction, float Tmin, float Tmax, float2 mipAndCone, RaytracingAccelerationStructure accelerationStructure, uint instanceInclusionMask )
{
    RayDesc rayDesc;
    rayDesc.Origin = origin;
    rayDesc.Direction = direction;
    rayDesc.TMin = Tmin;
    rayDesc.TMax = Tmax;

    RayQuery< RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES > rayQuery;
    rayQuery.TraceRayInline( accelerationStructure, 0, instanceInclusionMask, rayDesc );

    while( rayQuery.Proceed( ) )
        CheckNonOpaqueTriangle( rayQuery, mipAndCone );

    // TODO: reuse data if committed == candidate ( use T to check )
    GeometryProps props = ( GeometryProps )0;
    props.mip = mipAndCone.x;

    if( rayQuery.CommittedStatus( ) == COMMITTED_NOTHING )
    {
        props.hitT = INF;
        props.X = origin + direction * props.hitT;
        props.Xprev = props.X;
    }
    else
    {
        props.hitT = rayQuery.CommittedRayT( );

        // Instance
        uint instanceIndex = rayQuery.CommittedInstanceID( ) + rayQuery.CommittedGeometryIndex( );
        props.instanceIndex = instanceIndex;

        InstanceData instanceData = gIn_InstanceData[ instanceIndex ];

        // Texture offset and flags
        props.textureOffsetAndFlags = instanceData.textureOffsetAndFlags;

        // Transform
        float3x3 mObjectToWorld = ( float3x3 )rayQuery.CommittedObjectToWorld3x4( );
        float3x4 mOverloaded = float3x4( instanceData.mOverloadedMatrix0, instanceData.mOverloadedMatrix1, instanceData.mOverloadedMatrix2 ); \

        if( props.Has( FLAG_STATIC ) )
            mObjectToWorld = ( float3x3 )mOverloaded;

        float flip = Math::Sign( instanceData.scale ) * ( rayQuery.CommittedTriangleFrontFace( ) ? -1.0 : 1.0 );

        // Primitive
        uint primitiveIndex = instanceData.primitiveOffset + rayQuery.CommittedPrimitiveIndex( );
        PrimitiveData primitiveData = gIn_PrimitiveData[ primitiveIndex ];

        float worldArea = primitiveData.worldArea * instanceData.scale * instanceData.scale;

        // Barycentrics
        float3 barycentrics;
        barycentrics.yz = rayQuery.CommittedTriangleBarycentrics( );
        barycentrics.x = 1.0 - barycentrics.y - barycentrics.z;

        // Normal
        float3 n0 = Packing::DecodeUnitVector( primitiveData.n0, true );
        float3 n1 = Packing::DecodeUnitVector( primitiveData.n1, true );
        float3 n2 = Packing::DecodeUnitVector( primitiveData.n2, true );

        float3 N = barycentrics.x * n0 + barycentrics.y * n1 + barycentrics.z * n2;
        N = Geometry::RotateVector( mObjectToWorld, N );
        N = normalize( N * flip );
        props.N = -N; // TODO: why negated?

        // Curvature
    #if( USE_BETTER_CURVATURE == 1 )
        props.curvature = asfloat( primitiveData.curvatureAndBitangentSign & 0x7FFFFFFF ) / abs( instanceData.scale );
    #else
        float dnSq0 = Math::LengthSquared( n0 - n1 );
        float dnSq1 = Math::LengthSquared( n1 - n2 );
        float dnSq2 = Math::LengthSquared( n2 - n0 );
        float dnSq = max( dnSq0, max( dnSq1, dnSq2 ) );
        props.curvature = sqrt( dnSq / worldArea );
    #endif

        // Mip level
        float NoRay = abs( dot( direction, props.N ) );
        float a = props.hitT * mipAndCone.y;
        a *= Math::PositiveRcp( NoRay );
        a *= sqrt( primitiveData.uvArea / worldArea );

        float mip = log2( a );
        mip += MAX_MIP_LEVEL;
        mip = max( mip, 0.0 );
        props.mip += mip;

        // Uv
        props.uv = barycentrics.x * primitiveData.uv0 + barycentrics.y * primitiveData.uv1 + barycentrics.z * primitiveData.uv2;

        // Tangent
        float3 t0 = Packing::DecodeUnitVector( primitiveData.t0, true );
        float3 t1 = Packing::DecodeUnitVector( primitiveData.t1, true );
        float3 t2 = Packing::DecodeUnitVector( primitiveData.t2, true );

        float3 T = barycentrics.x * t0 + barycentrics.y * t1 + barycentrics.z * t2;
        T = Geometry::RotateVector( mObjectToWorld, T );
        T = normalize( T );
        float bitangentSign = 1.0 - 2.0 * float( primitiveData.curvatureAndBitangentSign >> 31 );
        props.T = float4( T, bitangentSign );

        props.X = origin + direction * props.hitT;
        if( !props.Has( FLAG_STATIC ) )
            props.Xprev = Geometry::AffineTransform( mOverloaded, props.X );
        else
            props.Xprev = props.X;
    }

    props.V = -direction;

    return props;
}

float GetDeltaEventRay( GeometryProps geometryProps, bool isReflection, float eta, out float3 Xoffset, out float3 ray )
{
    if( isReflection )
        ray = reflect( -geometryProps.V, geometryProps.N );
    else
    {
        float3 I = -geometryProps.V;
        float NoI = dot( geometryProps.N, I );
        float k = max( 1.0 - eta * eta * ( 1.0 - NoI * NoI ), 0.0 );

        ray = normalize( eta * I - ( eta * NoI + sqrt( k ) ) * geometryProps.N );
        eta = 1.0 / eta;
    }

    float amount = geometryProps.Has( FLAG_TRANSPARENT ) ? PT_GLASS_RAY_OFFSET : PT_BOUNCE_RAY_OFFSET;
    float s = Math::Sign( dot( ray, geometryProps.N ) );

    Xoffset = GetXoffset( geometryProps.X, geometryProps.N * s, amount );

    return eta;
}

struct GlassMotion
{
    float surfaceWeight;
    float weightedSurfaceDistance;
    float reflectionWeight;
};

struct TracePayload
{
    float3 radiance;
    float3 throughput;
    float accumulatedHitDist;
    float accumulatedCurvature;
    float eta;
};

// Trace glass to the next opaque hit or sky
bool TraceGlass( inout GeometryProps geometryProps, inout TracePayload payload, bool isReflection, float coneAngle, float seed, compiletime bool isDirectTracing, inout GlassMotion glassMotion )
{
    uint bounceMaxNum = isDirectTracing ? PT_GLASS_DIRECT_BOUNCES_NUM : PT_GLASS_INDIRECT_BOUNCES_NUM;
    float entryCurvature = -1.0;
    float pathWeight = 1.0;
    float3 primaryV = geometryProps.V;
    float primaryNoV = abs( dot( geometryProps.N, primaryV ) );
    float invSqPrimaryNoV = 1.0 / max( primaryNoV * primaryNoV, 1e-6 );

    [loop]
    for( uint bounce = 1; bounce <= bounceMaxNum; bounce++ )
    {
        if( !geometryProps.Has( FLAG_TRANSPARENT ) )
            break;

        // Split the primary event, sample later events with Fresnel
        float NoV = abs( dot( geometryProps.N, geometryProps.V ) );
        float F = BRDF::FresnelTerm_Dielectric( payload.eta, NoV );

        if( isDirectTracing && bounce == 1 )
            payload.throughput *= isReflection ? F : 1.0 - F;
        else
        {
            float rnd;
            if( isDirectTracing && !gRR && !gSR && gDenoiserType != DENOISER_REFERENCE )
                rnd = frac( seed + Sequence::Halton( bounce, 3 ) ); // Halton base 2 works worse
            else
                rnd = Rng::Hash::GetFloat( ); // SR, RR and REF prefer white noise

            isReflection = rnd < F;
        }

        float curvature = geometryProps.curvature;
        if( isDirectTracing )
        {
            // Estimate both reflection and transmission influence from the same geometry
            float distance = length( geometryProps.X - gCameraGlobalPos.xyz * ( 1.0 - gCameraGlobalPos.w ) );

            float reflectionQ = curvature * distance;
            float NoT = Math::Sqrt01( 1.0 - payload.eta * payload.eta * ( 1.0 - NoV * NoV ) );
            float refractionPower = abs( NoT - payload.eta * NoV ) * rsqrt( max( NoV * NoT, 1e-6 ) );
            float transmissionQ = reflectionQ * ( refractionPower / max( abs( 1.0 - payload.eta ), 1e-6 ) );
            float lens = 0.0;
            if( payload.eta > 1.0 )
                lens = ( 1.0 - 1.0 / payload.eta ) * transmissionQ * saturate( curvature * geometryProps.hitT );

            // Favor surface motion at silhouettes and account for focusing inside glass
            float grazing = ( 1.0 - NoV ) * ( 1.0 - NoV );
            float2 t = float2( reflectionQ, transmissionQ ) * grazing * grazing;
            float2 confidence = t / max( NoV * NoV * NoV * NoV + float2( t.x, transmissionQ ), 1e-6 );
            confidence.y = max( confidence.y, lens / ( 1.0 + lens ) );

            float surfaceConfidence = isReflection ? confidence.x : confidence.y;
            float reflectionConfidence = isReflection ? 1.0 : 0.0;

            // Smoothly average later reflection and transmission weights regardless of the sampled event to minimize noise in the guides
            if( bounce > 1 ) // the primary event is split explicitly
            {
                surfaceConfidence = confidence.x * F + confidence.y * ( 1.0 - F );
                float3 reflectedV = reflect( geometryProps.V, geometryProps.N );
                float turn = saturate( 0.5 * ( 1.0 - dot( primaryV, reflectedV ) ) * invSqPrimaryNoV );
                reflectionConfidence = F * turn;
            }

            glassMotion.reflectionWeight += ( 1.0 - glassMotion.reflectionWeight ) * pathWeight * reflectionConfidence;

            // Accumulate surface influence at its focused distance
            float w = ( 1.0 - glassMotion.surfaceWeight ) * pathWeight * saturate( surfaceConfidence );
            glassMotion.surfaceWeight += w;
            glassMotion.weightedSurfaceDistance += w * payload.accumulatedHitDist;

            // Event sampling already accounts for Fresnel probabilities. Count them again to suppress unnecessary noise
            // from later contributions reached through events with low probability
            if( bounce > 1 )
                pathWeight *= isReflection ? F : 1.0 - F;

            // Update curvature along the sampled path
            if( isReflection )
                entryCurvature = -1.0;
            else
            {
                curvature *= 0.5 * refractionPower;

                // Cancel opposing transmission curvature in the thin limit
                if( payload.eta > 1.0 && entryCurvature >= 0.0 )
                {
                    float opticalThickness = 2.0 * max( payload.eta * entryCurvature, curvature ) * geometryProps.hitT;
                    float pairCurvature = abs( payload.eta * entryCurvature - curvature );
                    curvature = lerp( pairCurvature - entryCurvature, curvature, saturate( opticalThickness * opticalThickness ) );
                }
                entryCurvature = payload.eta < 1.0 ? curvature : -1.0;
            }
        }

        float3 Xoffset, ray;
        payload.eta = GetDeltaEventRay( geometryProps, isReflection, payload.eta, Xoffset, ray );

        // Finish the incoming segment
        if( !isDirectTracing )
            payload.accumulatedHitDist += ApplyThinLensEquation( geometryProps.hitT, payload.accumulatedCurvature );

        payload.accumulatedCurvature += curvature;
        if( isDirectTracing )
            payload.accumulatedCurvature = max( payload.accumulatedCurvature, 0.0 );

        uint flags = bounce == bounceMaxNum ? FLAG_NON_TRANSPARENT : GEOMETRY_ALL;
        geometryProps = CastRay( Xoffset, ray, 0.0, INF, float2( geometryProps.mip, coneAngle ), gWorldTlas, flags );

        // Accumulate the outgoing virtual segment
        if( isDirectTracing )
            payload.accumulatedHitDist += ApplyThinLensEquation( geometryProps.hitT, payload.accumulatedCurvature );

        // TODO: per-medium IOR and extinction
        // TODO: fix for non-convex geometry
        if( payload.eta >= 1.0 && !geometryProps.IsMiss( ) )
            payload.throughput *= exp( -PT_GLASS_EXTINCTION * geometryProps.hitT * gUnitToMetersMultiplier );
    }

    return isReflection;
}

float2 GetBlueNoise( uint2 pixelPos, Texture2D<uint3> gIn_ScramblingRankingSpp, uint spp, uint frameIndex )
{
    // https://eheitzresearch.wordpress.com/772-2/
    // https://belcour.github.io/blog/research/publication/2019/06/17/sampling-bluenoise.html

    uint blueIndex = frameIndex & ( spp - 1 );
    uint3 A = gIn_ScramblingRankingSpp[ pixelPos & ( BLUE_NOISE_SPATIAL_DIM - 1 ) ];
    uint2 B = gIn_Sobol[ uint2( ( blueIndex ^ A.z ) & 255, 0 ) ].xy;
    float2 blue = ( float2( B ^ A.xy ) + 0.5 ) / 256.0;

    return blue;
}

uint GetImportanceSampleNum( float roughness, bool isDiffuse, float importance, uint sampleMaxNum )
{
    float sampleNum = ( sampleMaxNum - 1 ) * importance;
    sampleNum *= isDiffuse ? 1.0 : GetSpecMagicCurve( roughness );

    return 1 + uint( sampleNum + 0.5 );
}

// Cancel D using the bounded VNDF v3 reflection PDF
float GetGgxVndfDOverPdf( float3 Vlocal, float roughness )
{
    float alpha = saturate( roughness * roughness );
    float alpha2 = alpha * alpha;
    float2 stretchedV = alpha * Vlocal.xy;
    float lenSq = dot( stretchedV, stretchedV );
    float t = sqrt( lenSq + Vlocal.z * Vlocal.z );

    // Avoid cancellation in "t + Vlocal.z" for back-facing views
    if( Vlocal.z < 0.0 )
        return 2.0 * lenSq / ( t - Vlocal.z );

    float s = 1.0 + length( Vlocal.xy );
    float s2 = s * s;
    float k = ( 1.0 - alpha2 ) * s2 / ( s2 + alpha2 * Vlocal.z * Vlocal.z );

    return 2.0 * ( k * Vlocal.z + t );
}

float3 GetSpecularSamplingNormal( float3 V, float3 N, float3 Ng )
{
    // Adapt the normal before sampling, so the perfect reflection stays above geometry.
    // https://arxiv.org/html/1705.01263#A1.SS3
    float3 R = reflect( -V, N );
    float NoR = dot( Ng, R );
    if( NoR < 0.0 )
    {
        float b = abs( dot( Ng, N ) ) * 0.99;
        R = normalize( R + Ng * ( -NoR * Math::PositiveRcp( b ) ) );
        N = normalize( V + R );
    }

    return N;
}

// Compile-time flags for "GenerateRayAndUpdateThroughput"
#define GR_HAIR 0x1
#define GR_ALLOW_BN 0x2
#define GR_PREV_EMISSION 0x4

float3 GenerateRayAndUpdateThroughput( inout GeometryProps geometryProps, inout MaterialProps materialProps, inout float3 throughput, uint sampleMaxNum, bool isDiffuse, uint2 pixelPos, uint pathIndex, uint bounceIndex, uint flags, out float resamplingWeight )
{
    bool isHair = RTXCR_INTEGRATION && ( flags & GR_HAIR ) != 0 && geometryProps.Has( FLAG_HAIR );
    bool isTransmission = USE_TRANSLUCENCY && geometryProps.Has( FLAG_LEAF ) && isDiffuse && Rng::Hash::GetFloat( ) < PT_LEAF_TRANSLUCENCY; // white noise is fine here
    bool useBlueNoise = ( flags & GR_ALLOW_BN ) != 0 && USE_BLUE_NOISE_FOR_RAY_GENERATION;

    if( !isHair && !isDiffuse )
        materialProps.N = GetSpecularSamplingNormal( geometryProps.V, materialProps.N, geometryProps.N );

    float3x3 mLocalBasis = isHair ? GetHairBasis( materialProps.N, materialProps.T ) : Geometry::GetBasis( materialProps.N );
    float3 Vlocal = Geometry::RotateVector( mLocalBasis, geometryProps.V );

    // Get blue noise base
    float2 blueBase = 0;
    if( useBlueNoise )
    {
        uint frameIndex = ( gTracingMode == RESOLUTION_HALF ) ? ( gFrameIndex >> 1 ) : gFrameIndex;

        #if( NRD_MODE < OCCLUSION )
            blueBase = GetBlueNoise( pixelPos + bounceIndex, gIn_ScramblingRanking32, 32, frameIndex ); // longer for radiance, ideally should ~match NRD max history length setting
        #else
            blueBase = GetBlueNoise( pixelPos + bounceIndex, gIn_ScramblingRanking8, 8, frameIndex ); // shorter for occlusion
        #endif

        // Shift the sequence by a screen-uniform value to get unique sequences per "pathIndex" and "bounceIndex"
        blueBase += Sequence::Weyl2D( rsqrt( float2( 5.0, 7.0 ) ), pathIndex );
        blueBase += Sequence::Weyl2D( rsqrt( float2( 11.0, 13.0 ) ), bounceIndex );
    }

    // Importance sampling
    float2 mipAndCone = GetConeAngleFromRoughness( geometryProps.mip, isDiffuse ? 1.0 : materialProps.roughness );
    float3 Xoffset = isTransmission ? ( geometryProps.X - PT_LEAF_THICKNESS * geometryProps.N ) : GetXoffset( geometryProps.X, geometryProps.N );

    float3 rayLocal = 0;
    float sumIntensity = 0.0;
    float chosenIntensity = 1.0; // overwritten by the first weighted candidate

    // Find the maximum intensity among the lights the query can hit ( all lights or just nearby ones )
    float2 emissionIntensities = ( ( flags & GR_PREV_EMISSION ) != 0 ) ? gEmissionIntensitiesPrev : gEmissionIntensities;
    float baseIntensity = max( emissionIntensities.x, emissionIntensities.y ) / ( PT_RESAMPLING_WEIGHT_MAX - 1.0 ); // keep non-light candidates selectable
    if( USE_IS_BASE_INTENSITY_FROM_SHARC && sampleMaxNum > 1 )
    {
        SharcParameters sharcParams = GetSharcParameters( );
        SharcHitData sharcHitData = GetSharcHitData( geometryProps, materialProps, 1.0 );

        float3 radiance = 0;
        if( SharcGetCachedRadiance( sharcParams, sharcHitData, radiance, false ) )
            baseIntensity = Color::Luminance( radiance );
    }

    for( uint sampleIndex = 0; sampleIndex < sampleMaxNum; sampleIndex++ )
    {
        // Get random
        float2 rnd = Rng::Hash::GetFloat2( );
        if( useBlueNoise )
            rnd = frac( blueBase + Sequence::Halton2D( sampleIndex ) ); // "Weyl2D" works worse...

        // Generate a ray in local space
        float3 candidateRayLocal;
    #if( RTXCR_INTEGRATION == 1 )
        if( isHair )
        {
            float3 rand[2] = { float3( Rng::Hash::GetFloat2( ), rnd.y ), float3( Rng::Hash::GetFloat2( ), 0.0 ) }; // TODO: blue noise support

            float3 specular = 0.0;
            float3 diffuse = 0.0;
            float pdf = 0.0;

            RTXCR_HairInteractionSurface hairSurface = Hair_GetSurface( Vlocal );
            RTXCR_HairMaterialInteractionBcsdf hairMaterial = Hair_GetMaterial( );
            RTXCR_SampleFarFieldBcsdf( hairSurface, hairMaterial, Vlocal, 2.0 * rnd.x - 1.0, rand, candidateRayLocal, specular, diffuse, pdf );
        }
        else
    #endif
        if( isDiffuse )
            candidateRayLocal = ImportanceSampling::Cosine::GetRay( rnd );
        else
        {
            float3 Hlocal = ImportanceSampling::VNDF::GetRay( rnd, materialProps.roughness, Vlocal, PT_SPEC_LOBE_ENERGY );
            candidateRayLocal = reflect( -Vlocal, Hlocal );
        }

        // If IS enabled, check the candidate in LightBVH
        float lightIntensity = 0.0;
        if( sampleMaxNum > 1 )
        {
            float3 candidateRay = Geometry::RotateVectorInverse( mLocalBasis, candidateRayLocal );

            // Ensure correct check for transmission
            if( isTransmission )
                candidateRay = -candidateRay;

            float2 lightProps = CastLightRay_AnyHit( Xoffset, candidateRay, 0.0, INF, mipAndCone, gLightTlas, FLAG_NON_TRANSPARENT, emissionIntensities );
            lightIntensity = lightProps.y;

            // Refine specular and hair weights using visibility
            if( USE_IS_VISIBILITY && lightIntensity != 0.0 && !isDiffuse )
            {
                float distanceToOccluder = CastVisibilityRay_AnyHit( Xoffset, candidateRay, 0.0, lightProps.x, mipAndCone, gWorldTlas, FLAG_NON_TRANSPARENT );
                lightIntensity *= distanceToOccluder >= lightProps.x;
            }

            // Bound weights so the correction clamp only guards rounding.
            // One emitter-hit candidate at weight "K * baseIntensity" among "M - 1" non-emitter candidates has selection probability "K / ( K + M - 1 )", where K = PT_RESAMPLING_WEIGHT_MAX.
            // With 16 candidates: K = 8 gives ~35%, K = 32 gives ~68%
            lightIntensity = min( lightIntensity, ( PT_RESAMPLING_WEIGHT_MAX - 1.0 ) * baseIntensity );

            lightIntensity += baseIntensity;
        }

        // Potentially fall back to non-IS ray
        if( sampleIndex == 0 )
            rayLocal = candidateRayLocal;

        // Weighted Reservoir Sampling: brighter hits have a mathematically higher chance to "overwrite" the choice
        sumIntensity += lightIntensity;

        if( lightIntensity != 0.0 && Rng::Hash::GetFloat( ) * sumIntensity < lightIntensity ) // white noise is fine here
        {
            rayLocal = candidateRayLocal;
            chosenIntensity = lightIntensity;
        }
    }

    resamplingWeight = 1.0;

    // Normalize the reservoir selection, including the base weight for indirect lighting. With no weighted candidates, keep the original lobe sample and throughput
    if( sumIntensity != 0.0 )
    {
        resamplingWeight = sumIntensity / ( chosenIntensity * sampleMaxNum );

        // Guard rounding at the weight limit
        resamplingWeight = min( resamplingWeight, PT_RESAMPLING_WEIGHT_MAX );

        throughput *= resamplingWeight;
    }

    // Update throughput
#if( NRD_MODE < OCCLUSION )
    float3 albedo, Rf0;
    BRDF::ConvertBaseColorMetalnessToAlbedoRf0( materialProps.baseColor, materialProps.metalness, albedo, Rf0 );

    float3 Nlocal = float3( 0, 0, 1 );
    float3 Hlocal = normalize( Vlocal + rayLocal );

    float NoL = saturate( dot( Nlocal, rayLocal ) );
    float VoH = abs( dot( Vlocal, Hlocal ) );

#if( RTXCR_INTEGRATION == 1 )
    if( isHair )
    {
        float3 specular = 0.0;
        float3 diffuse = 0.0;
        float pdf = 0.0;

        RTXCR_HairInteractionSurface hairGeometry = Hair_GetSurface( Vlocal );
        RTXCR_HairMaterialInteractionBcsdf hairMaterial = Hair_GetMaterial( );
        RTXCR_HairFarFieldBcsdfEval( hairGeometry, hairMaterial, rayLocal, Vlocal, specular, diffuse, pdf );

        throughput *= pdf > 0.0 ? ( specular + diffuse ) / pdf : 0.0;
    }
    else
#endif
    if( isTransmission )
    {
        rayLocal = -rayLocal;
        geometryProps.X -= PT_LEAF_THICKNESS * geometryProps.N;

        float Kdiff = 1.0 / Math::Pi( 1.0 ); // standard Lambert
        Kdiff /= PT_LEAF_TRANSLUCENCY;

        // NoL is canceled by "Cosine" distribution
        throughput *= Math::Pow01( albedo, 1.2 ); // "greener" for foliage  because the chlorophyll absorbs other wavelengths more efficiently than it does during a surface reflection
        throughput *= Math::Pi( 1.0 ) * Kdiff; // PI ( from sampler ) / PI ( from Kdiff )
    }
    else if( isDiffuse )
    {
        float NoV = abs( dot( Nlocal, Vlocal ) );

        float Kdiff = BRDF::DiffuseTerm_Burley( materialProps.roughness, NoL, NoV, VoH );
        if( geometryProps.Has( FLAG_LEAF ) )
            Kdiff /= 1.0 - PT_LEAF_TRANSLUCENCY;

        // NoL is canceled by "Cosine" distribution
        throughput *= albedo;
        throughput *= Math::Pi( 1.0 ) * Kdiff; // PI ( from sampler ) / PI ( from Kdiff )
    }
    else
    {
        float NoV = abs( Vlocal.z );
        float NoH = saturate( Hlocal.z );
        float G = BRDF::GeometryTermMod( materialProps.roughness, NoL, NoV, VoH, NoH );
        float3 F = BRDF::FresnelTerm( Rf0, VoH );
        float DOverPdf = GetGgxVndfDOverPdf( Vlocal, materialProps.roughness );

        throughput *= F * G * NoL * DOverPdf * PT_SPEC_LOBE_ENERGY;
        throughput *= GetSpecularEnergyCompensation( materialProps.baseColor, materialProps.metalness, materialProps.roughness, NoV, VoH );
    }
#endif

    // Transform to world space
    float3 ray = Geometry::RotateVectorInverse( mLocalBasis, rayLocal );

    // Reject remaining below-geometry samples without changing the sampled direction
    if( !isTransmission && !isHair && dot( geometryProps.N, ray ) < 0.0 )
        throughput = 0.0;

    return ray;
}

//==========================================
// LIGHTING
//==========================================

float3 SampleSunDirection( float2 rnd )
{
    rnd = ImportanceSampling::Cosine::GetRay( rnd ).xy;
    rnd *= gTanSunAngularRadius;

    return normalize( gSunBasisX.xyz * rnd.x + gSunBasisY.xyz * rnd.y + gSunDirection.xyz );
}

// Compile-time flags for "GetLighting"
#define LIGHTING    0x01
#define SHADOW      0x02
#define SSS         0x04

float3 GetLighting( GeometryProps geometryProps, MaterialProps materialProps, compiletime uint flags, out float3 Xshadow )
{
    float3 lighting = 0.0;

    // Lighting
    Xshadow = geometryProps.X;

#if( NRD_MODE < OCCLUSION )
    if( ( flags & LIGHTING ) != 0 )
    {
        float3 Csun = GetSunIntensity( gSunDirection.xyz );
        float3 Csky = GetSkyIntensity( -geometryProps.V );
        float NoL = saturate( dot( geometryProps.N, gSunDirection.xyz ) );
        bool isSSS = ( flags & SSS ) != 0 && geometryProps.Has( FLAG_SKIN );
        float minThreshold = isSSS ? -0.2 : 0.03; // TODO: hand-tuned for SSS, a helper in RTXCR SDK is needed
        float shadow = Math::SmoothStep( minThreshold, 0.1, NoL );

    #if( RTXCR_INTEGRATION == 1 )
        // HAIR MATERIAL
        if( geometryProps.Has( FLAG_HAIR ) )
        {
            float3x3 mLocalBasis = GetHairBasis( materialProps.N, materialProps.T );
            float3 Vlocal = Geometry::RotateVector( mLocalBasis, geometryProps.V );
            float3 Llocal = Geometry::RotateVector( mLocalBasis, gSunDirection.xyz );

            float pdf = 0.0;
            float3 bsdfSpecular = 0.0;
            float3 bsdfDiffuse = 0.0;

            RTXCR_HairInteractionSurface hairGeometry = Hair_GetSurface( Vlocal );
            RTXCR_HairMaterialInteractionBcsdf hairMaterial = Hair_GetMaterial( );
            RTXCR_HairFarFieldBcsdfEval( hairGeometry, hairMaterial, Llocal, Vlocal, bsdfSpecular, bsdfDiffuse, pdf );

            lighting = Csun * ( bsdfSpecular + bsdfDiffuse );
        }
        else
    #endif
        // COMMON MATERIAL
        if( shadow != 0.0 )
        {
            // Extract materials
            float3 albedo, Rf0;
            BRDF::ConvertBaseColorMetalnessToAlbedoRf0( materialProps.baseColor.xyz, materialProps.metalness, albedo, Rf0 );

            // Pseudo sky importance sampling
            float3 Cimp = lerp( Csky, Csun, Math::SmoothStep( 0.0, 0.2, materialProps.roughness ) );
            Cimp *= Math::SmoothStep( -0.01, 0.05, gSunDirection.z );
            Cimp *= float( USE_WHITE_FURNACE == 0 ); // furnace radiance is already integrated by the path tracer

            // Common BRDF
            float3 N = materialProps.N;
            float3 L = gSunDirection.xyz;
            float3 V = geometryProps.V;
            float3 H = normalize( L + V );

            float NoL = saturate( dot( N, L ) );
            float NoH = saturate( dot( N, H ) );
            float VoH = saturate( dot( V, H ) );
            float NoV = abs( dot( N, V ) );

            float D = BRDF::DistributionTerm( materialProps.roughness, NoH );
            float G = BRDF::GeometryTermMod( materialProps.roughness, NoL, NoV, VoH, NoH );
            float3 F = BRDF::FresnelTerm( Rf0, VoH );
            float Kdiff = BRDF::DiffuseTerm( materialProps.roughness, NoL, NoV, VoH );

            float3 Cspec = saturate( F * D * G * NoL ) * GetSpecularEnergyCompensation( materialProps.baseColor, materialProps.metalness, materialProps.roughness, NoV, VoH );
            float3 Cdiff = Kdiff * Csun * albedo * NoL;

            lighting = Cspec * Cimp;

        #if( RTXCR_INTEGRATION == 1 )
            // SSS-DIFFUSE MATERIAL ( SKIN )
            if( isSSS )
            {
                RTXCR_SubsurfaceMaterialData sssMaterial = ( RTXCR_SubsurfaceMaterialData )0;
                sssMaterial.transmissionColor = albedo;
                sssMaterial.scatteringColor = float3( 1.0, 0.3, 0.1 );
                sssMaterial.scale = 0.4 / gUnitToMetersMultiplier; // TODO: units dependent! cm!
                sssMaterial.g = 0.0;

                float3 Xoffset = GetXoffset( geometryProps.X, geometryProps.N, PT_SHADOW_RAY_OFFSET );
                float3x3 mLocalBasis = Geometry::GetBasis( geometryProps.N );
                RTXCR_SubsurfaceInteraction sssGeometry = RTXCR_CreateSubsurfaceInteraction( Xoffset, mLocalBasis[ 2 ], mLocalBasis[ 0 ], mLocalBasis[ 1 ] );

                const bool TRANSMISSION = false; // no expensive transmission, i.e. single scattering

                RTXCR_SubsurfaceSample sssSample;
                RTXCR_EvalBurleyDiffusionProfile( sssMaterial, sssGeometry, 0.004 / gUnitToMetersMultiplier, TRANSMISSION, Rng::Hash::GetFloat2( ), sssSample ); // TODO: units dependent! m?

                float2 mipAndCone = GetConeAngleFromRoughness( geometryProps.mip, 0.0 );
                geometryProps = CastRay( sssSample.samplePosition, -sssGeometry.normal, 0.0, INF, mipAndCone, gWorldTlas, FLAG_NON_TRANSPARENT ); // TODO: project to g-buffer?

                if( !geometryProps.IsMiss( ) && geometryProps.Has( FLAG_SKIN ) ) // TODO: another try is needed if this fails, but we can fallback to diffuse without SSS
                {
                    Xshadow = geometryProps.X;
                    materialProps = GetMaterialProps( geometryProps );

                    float NoL = saturate( dot( materialProps.N, L ) );
                    Cdiff = RTXCR_EvalBssrdf( sssSample, Csun, NoL );
                }
            }
        #endif

            lighting += Cdiff * ( 1.0 - F );
            lighting *= shadow;
        }
    }
    else
        lighting = 1.0;

    // Shadow
    const uint instanceInclusionMask = FLAG_NON_TRANSPARENT; // Default shadow rays must ignore transparency // TODO: what about translucency?

    if( ( flags & SHADOW ) != 0 && gSunDirection.z > 0.0 && Color::Luminance( lighting ) != 0 )
    {
        float2 rnd = Rng::Hash::GetFloat2( );
        float3 sunDirection = SampleSunDirection( rnd );
        float3 Xoffset = GetXoffset( geometryProps.X, sunDirection, PT_SHADOW_RAY_OFFSET );
        float2 mipAndCone = GetConeAngleFromAngularRadius( geometryProps.mip, gTanSunAngularRadius );

        float hitT = CastVisibilityRay_AnyHit( Xoffset, sunDirection, 0.0, INF, mipAndCone, gWorldTlas, instanceInclusionMask );
        lighting *= float( hitT == INF );
    }

#endif

    return lighting;
}

float3 GetLighting( GeometryProps geometryProps, MaterialProps materialProps, uint flags )
{
    float3 unused;
    return GetLighting( geometryProps, materialProps, flags, unused );
}

float ReprojectIrradiance( bool isPrevFrame, bool isTransmission, Texture2D<float3> texDiff, Texture2D<float4> texSpecViewZ, GeometryProps geometryProps, uint2 pixelPos, out float3 Ldiff, out float3 Lspec )
{
    // Get UV and ignore back projection
    float2 uv = Geometry::GetScreenUv( isPrevFrame ? gWorldToClipPrev : gWorldToClip, geometryProps.X, true ) - gJitter;

    float2 rescale = ( isPrevFrame ? gRectSizePrev : gRectSize ) * gInvRenderSize;
    float4 data = texSpecViewZ.SampleLevel( gNearestClamp, uv * rescale, 0 );
    float prevViewZ = abs( data.w ) / FP16_VIEWZ_SCALE;

    // Initial state
    float weight = 1.0;
    float2 pixelUv = float2( pixelPos + 0.5 ) * gInvRectSize;

    // Relaxed checks for transmission
    float viewZ = abs( Geometry::AffineTransform( isPrevFrame ? gWorldToViewPrev : gWorldToView, geometryProps.X ).z );
    float err = ( viewZ - prevViewZ ) * Math::PositiveRcp( max( viewZ, prevViewZ ) );

    if( isTransmission )
    {
        // Confidence - viewZ ( PSR makes prevViewZ further than the original primary surface )
        weight *= Math::LinearStep( 0.01, 0.005, saturate( err ) );

        // Fade-out on screen edges ( hard )
        weight *= all( saturate( uv ) == uv );
    }
    else
    {
        // Confidence - viewZ
        weight *= Math::LinearStep( 0.01, 0.005, abs( err ) );

        // Fade-out on screen edges ( soft )
        float2 f = Math::LinearStep( 0.0, 0.1, uv ) * Math::LinearStep( 1.0, 0.9, uv );
        weight *= f.x * f.y;

        // Confidence - ignore back-facing
        // Instead of storing previous normal we can store previous NoL, if signs do not match we hit the surface from the opposite side
        float NoL = dot( geometryProps.N, gSunDirection.xyz );
        weight *= float( NoL * Math::Sign( data.w ) > 0.0 );

        // Confidence - ignore too short rays
        float2 uv = Geometry::GetScreenUv( gWorldToClip, geometryProps.X, true ) - gJitter;
        float d = length( ( uv - pixelUv ) * gRectSize );
        weight *= Math::LinearStep( 1.0, 3.0, d );
    }

    // Ignore sky
    weight *= float( !geometryProps.IsMiss( ) );

    // Add global confidence
    if( isPrevFrame )
        weight *= gUsePrevFrame * GetHistoryWeight( PT_PREV_FRAME_HISTORY_ACCEL );

    // Read data
    Ldiff = texDiff.SampleLevel( gNearestClamp, uv * rescale, 0 );
    Lspec = data.xyz;

    // Avoid NANs
    [flatten]
    if( any( isnan( Ldiff ) | isinf( Ldiff ) | isnan( Lspec ) | isinf( Lspec ) ) || NRD_MODE >= OCCLUSION ) // TODO: needed?
    {
        Ldiff = 0;
        Lspec = 0;
        weight = 0;
    }

    // Avoid really bad reprojection
    float f = saturate( weight / 0.001 );
    Ldiff *= f;
    Lspec *= f;

    return weight;
}
