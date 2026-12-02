// © 2026 NVIDIA Corporation

#include "Shared.hlsli"

NRI_FORMAT("unknown") NRI_RESOURCE( RWTexture2D<float4>, gInOut_History, u, 0, SET_OTHER );
NRI_RESOURCE( Texture2D<float4>, gIn_Moments, t, 0, SET_OTHER );

[numthreads( 16, 16, 1 )]
void main( uint2 pixelPos : SV_DispatchThreadID )
{
    if( any( pixelPos >= gImportanceSize ) )
        return;

    float4 moments = 0;
    float2 weightSum = 0;

    [unroll]
    for( uint y = 0; y < PT_IMPORTANCE_DOWNSCALE; y++ )
    {
        [unroll]
        for( uint x = 0; x < PT_IMPORTANCE_DOWNSCALE; x++ )
        {
            uint2 pos = pixelPos * PT_IMPORTANCE_DOWNSCALE + uint2( x, y );
            float4 sampleMoments = gIn_Moments[ pos ];

            float2 weight = float( all( pos < gSharcRenderSize ) );
            weight *= float2( sampleMoments.xz >= 0.0 ); // ignore missing data

            moments += DecodeImportanceMoments( sampleMoments ) * weight.xxyy;
            weightSum += weight;
        }
    }

    moments /= max( weightSum.xxyy, 1.0 );

    float4 history = gInOut_History[ pixelPos ];

    float historyWeight = GetHistoryWeight( PT_IMPORTANCE_HISTORY_SCALE );
    float2 weight = float2( weightSum > 0.0 );
    weight *= float2( history.xz >= 0.0 ); // check before decoding
    weight *= historyWeight;

    history = DecodeImportanceMoments( history );
    history = historyWeight == 0.0 ? moments : history;

    moments = lerp( moments, history, weight.xxyy );
    moments.xz -= float2( weightSum == 0.0 ); // keep missing data distinct from a zero mean

    gInOut_History[ pixelPos ] = EncodeImportanceMoments( moments );
}
