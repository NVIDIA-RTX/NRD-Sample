// © 2026 NVIDIA Corporation

#include "Shared.hlsli"

NRI_RESOURCE( Texture2D<float4>, gIn_History, t, 0, SET_OTHER );
NRI_FORMAT("unknown") NRI_RESOURCE( RWTexture2D<float2>, gOut_Importance, u, 0, SET_OTHER );

float2 GetImportanceFromMoments( float2 m1, float2 m2 )
{
    float2 variance = max( m2 - m1 * m1, 0.0 );
    float2 importance = variance / ( variance + PT_IMPORTANCE_VARIANCE_THRESHOLD );

    return importance * float2( m1 >= PT_IMPORTANCE_MIN_CONTRIBUTION );
}

[numthreads( 16, 16, 1 )]
void main( int2 pixelPos : SV_DispatchThreadID )
{
    if( any( pixelPos >= gImportanceSize ) )
        return;

    float2 importanceSum = 0;
    float2 weightSum = 0;

    [unroll]
    for( int y = -PT_IMPORTANCE_SPATIAL_RADIUS; y <= PT_IMPORTANCE_SPATIAL_RADIUS; y++ )
    {
        [unroll]
        for( int x = -PT_IMPORTANCE_SPATIAL_RADIUS; x <= PT_IMPORTANCE_SPATIAL_RADIUS; x++ )
        {
            int2 pos = pixelPos + int2( x, y );
            float4 moments = gIn_History[ pos ];

            const float2 offset = float2( x, y ) / PT_IMPORTANCE_SPATIAL_RADIUS;
            const float gaussian = exp( -0.5 * dot( offset, offset ) );

            float2 weight = gaussian;
            weight *= float( all( uint2( pos ) < gImportanceSize ) );
            weight *= float2( moments.xz >= 0.0 ); // ignore missing data

            moments = DecodeImportanceMoments( moments );

            importanceSum += GetImportanceFromMoments( moments.xz, moments.yw ) * weight;
            weightSum += weight;
        }
    }

    float2 importance = importanceSum / max( weightSum, 1e-6 );

    float2 complement = 1.0 - importance;
    importance *= importance;

    gOut_Importance[ pixelPos ] = importance / ( importance + 0.5 * complement * complement );
}
