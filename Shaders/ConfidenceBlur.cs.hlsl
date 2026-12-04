// © 2024 NVIDIA Corporation

#include "Shared.hlsli"

struct PushConstants
{
    float step;
};

NRI_ROOT_CONSTANTS( PushConstants, g_PushConstants, 1, SET_ROOT );

// Inputs
NRI_RESOURCE( Texture2D<float4>, gIn_Gradient, t, 0, SET_OTHER );
NRI_RESOURCE( Texture2D<float4>, gIn_Moments, t, 1, SET_OTHER );
NRI_RESOURCE( Texture2D<float3>, gIn_SharcData, t, 2, SET_OTHER );

// Outputs
NRI_FORMAT("unknown") NRI_RESOURCE( RWTexture2D<float4>, gOut_Gradient, u, 0, SET_OTHER );
NRI_FORMAT("unknown") NRI_RESOURCE( RWTexture2D<float4>, gOut_Moments, u, 1, SET_OTHER );

float2 GetGeometryWeightParams( float3 Nv, float3 Xv )
{
    const float planeDistSensitivity = 0.02;

    float frustumSize = gRectSize.x * gUnproject * lerp( abs( Xv.z ), 1.0, abs( gOrthoMode ) );
    float norm = planeDistSensitivity * frustumSize;
    float a = 1.0 / norm;
    float b = dot( Nv, Xv ) * a;

    return float2( a, -b );
}

#define ComputeNonExponentialWeight( x, px, py ) \
    Math::SmoothStep( 1.0, 0.0, abs( ( x ) * px + py ) )

[numthreads( 16, 16, 1 )]
void main( uint2 pixelPos : SV_DispatchThreadID )
{
    if( any( pixelPos >= gSharcRenderSize ) )
        return;

    float2 pixelUv = ( pixelPos + 0.5 ) * gInvSharcRenderSize;

    float4 data0 = gIn_Gradient[ pixelPos ]; // prev data! correct for gradients, a trade-off for importance
    float z0 = data0.w / FP16_VIEWZ_SCALE;
    bool isLastPass = g_PushConstants.step == 5.0;

    if( abs( z0 ) > INF )
    {
        gOut_Gradient[ pixelPos ] = float4( isLastPass, data0.yzw );
        gOut_Moments[ pixelPos ] = 0;

        return;
    }

    float3 Xv0 = Geometry::ReconstructViewPosition( pixelUv, gCameraFrustum, z0, gOrthoMode );
    float3 Nv0 = Packing::DecodeUnitVector( data0.yz );
    float2 geometryWeightParams = GetGeometryWeightParams( Nv0, Xv0 );
    float gradient = data0.x;
    float sum = 1.0;

    float4 moments = gIn_Moments[ pixelPos ];
    float2 uvStep = g_PushConstants.step * gInvSharcRenderSize;

    [unroll]
    for( int i = -2; i <= 2; i++ )
    {
        [unroll]
        for( int j = -2; j <= 2; j++ )
        {
            if( i == 0 && j == 0 )
                continue;

            float2 uv = pixelUv + float2( i, j ) * uvStep;
            float4 data = gIn_Gradient.SampleLevel( gNearestClamp, uv, 0 );
            float4 m = gIn_Moments.SampleLevel( gNearestClamp, uv, 0 );

            // Gaussian weight
            float d = length( float2( i, j ) ) / 2.0;
            float w = exp( -2.0 * d * d );

            // Plane distance weight
            float z = data.w / FP16_VIEWZ_SCALE;
            float3 Xv = Geometry::ReconstructViewPosition( uv, gCameraFrustum, z, gOrthoMode );
            float NoX = dot( Nv0, Xv );
            w *= ComputeNonExponentialWeight( NoX, geometryWeightParams.x, geometryWeightParams.y );

            // Normal weight
            float3 Nv = Packing::DecodeUnitVector( data.yz );
            float NoN = saturate( dot( Nv0, Nv ) );
            w *= NoN * NoN;
            w *= float( all( saturate( uv ) == uv ) );

            // Accumulate
            gradient += data.x * w;
            moments += m * w;
            sum += w;
        }
    }

    gradient /= sum;
    moments /= sum;

    // Last pass
    if( isLastPass )
    {
        // Convert "gradient" to "history confidence"
        gradient = Color::HdrToLinear_Uncharted( gradient ).x; // or normalize to the blurred final image or SHARC cache
        gradient = 1.0 - Color::ToSrgb( saturate( gradient ) ).x;

        if( gDenoiserType == DENOISER_RELAX )
            gradient *= gradient; // TODO: RELAX uses "history confidence" differently...

        // ( Optional ) dithering
        float dither = Sequence::Bayer4x4( pixelPos, gFrameIndex );
        gradient += ( dither - 0.5 ) / float( gMaxAccumulatedFrameNum + 1 );

        // Convert emission moments into IS importance
        float radiance = gIn_SharcData[ pixelPos ].z + PT_IMPORTANCE_LUMINANCE_BIAS;
        float2 norm = 1.0 / float2( radiance, radiance * radiance );
        moments *= norm.xyxy;

        float2 variance = max( moments.yw - moments.xz * moments.xz, 0.0 );
        float2 importance = variance / ( variance + PT_IMPORTANCE_VARIANCE_THRESHOLD );
        float2 complement = 1.0 - importance;
        importance *= importance;
        importance /= importance + 0.5 * complement * complement;
        importance *= float2( importance.xy > PT_IMPORTANCE_CUTOFF );

        moments = float4( importance, 0.0, 0.0 );
    }

    gOut_Gradient[ pixelPos ] = float4( saturate( gradient ), data0.yzw );
    gOut_Moments[ pixelPos ] = moments;
}
