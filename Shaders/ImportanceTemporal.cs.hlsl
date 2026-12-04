// © 2026 NVIDIA Corporation

#include "Shared.hlsli"

NRI_RESOURCE( Texture2D<float4>, gIn_Moments, t, 0, SET_OTHER );
NRI_RESOURCE( Texture2D<float3>, gIn_SharcData, t, 1, SET_OTHER );
NRI_RESOURCE( Texture2D<float4>, gIn_History, t, 2, SET_OTHER );
NRI_RESOURCE( Texture2D<float>, gIn_HistoryLength, t, 3, SET_OTHER );

NRI_FORMAT("unknown") NRI_RESOURCE( RWTexture2D<float>, gOut_HistoryLength, u, 1, SET_OTHER );
NRI_FORMAT("unknown") NRI_RESOURCE( RWTexture2D<float4>, gOut_History, u, 0, SET_OTHER );

[numthreads( 16, 16, 1 )]
void main( uint2 pixelPos : SV_DispatchThreadID )
{
    if( any( pixelPos >= gSharcRenderSize ) )
        return;

    float4 moments = gIn_Moments[ pixelPos ];
    float3 sharcData = gIn_SharcData[ pixelPos ];

    float2 historyPos = float2( pixelPos + 0.5 ) + sharcData.xy;
    float2 historyUv = historyPos * gInvSharcRenderSize;

    float historyLength = gIn_HistoryLength.SampleLevel( gLinearClamp, historyUv, 0 );
    historyLength = min( historyLength, PT_IMPORTANCE_HISTORY_ACCEL * gMaxAccumulatedFrameNum );
    historyLength *= all( saturate( historyUv ) == historyUv );
    historyLength = gFrameIndex == 0 ? 0.0 : historyLength;

    const float exposureScale = gExposure / gExposurePrev;
    const float2 exposureScales = float2( exposureScale, exposureScale * exposureScale );

    float4 history = gIn_History.SampleLevel( gLinearClamp, historyUv, 0 );
    history *= exposureScales.xyxy;
    history = historyLength == 0.0 ? moments : history;

    float w = 1.0 / ( 1.0 + historyLength );
    moments = lerp( history, moments, w );

    gOut_History[ pixelPos ] = min( moments, FP16_MAX );
    gOut_HistoryLength[ pixelPos ] = historyLength + 1.0;
}
