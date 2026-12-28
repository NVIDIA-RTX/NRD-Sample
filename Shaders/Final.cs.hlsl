// © 2022 NVIDIA Corporation

#include "Shared.hlsli"

NRI_RESOURCE( Texture2D<float4>, gIn_PostAA, t, 0, SET_OTHER );
NRI_RESOURCE( Texture2D<float4>, gIn_PreAA, t, 1, SET_OTHER );
NRI_RESOURCE( Texture2D<float4>, gIn_Validation, t, 2, SET_OTHER );
NRI_RESOURCE( Texture2D<float4>, gIn_Importance, t, 3, SET_OTHER );

NRI_FORMAT("unknown") NRI_RESOURCE( RWTexture2D<float3>, gOut_Final, u, 0, SET_OTHER );

[numthreads( 16, 16, 1 )]
void main( uint2 pixelPos : SV_DispatchThreadID )
{
    float2 pixelUv = float2( pixelPos + 0.5 ) * gInvOutputSize;

    // Do not generate NANs for unused threads
    if( any( pixelUv > 1.0 ) )
        return;

    // Noisy input
    float3 input = gIn_PreAA.SampleLevel( gNearestClamp, pixelUv * gRectSize * gInvRenderSize, 0 ).xyz;

    input = ApplyTonemap( input );

    // Upsamped
    float3 upsampled = gIn_PostAA[ pixelPos ].xyz;

    // Split screen - noisy input / denoised output
    float3 result = pixelUv.x < gSeparator ? input : upsampled;

    // Debug
    if( gOnScreen != SHOW_FINAL )
    {
        if( gOnScreen == SHOW_IS_DIFFUSE_IMPORTANCE || gOnScreen == SHOW_IS_SPECULAR_IMPORTANCE )
        {
            float2 importance = USE_IMPORTANCE_SAMPLING ? gIn_Importance.SampleLevel( gLinearClamp, pixelUv, 0 ).xy : 0.0;
            float lobeImportance = gOnScreen == SHOW_IS_DIFFUSE_IMPORTANCE ? importance.x : importance.y;

            result = lerp( Color::Luminance( result ), Color::ColorizeZucconi( lobeImportance ), lobeImportance );
        }
        else
        {
            uint2 debugPixelPos = uint2( pixelUv * gRectSize );
            float4 debug = gInOut_Debug[ debugPixelPos ];

            result = debug.xyz / max( debug.w, 1.0 ); // specular mip views accumulate multiple paths

            if( NRD_MODE < OCCLUSION && gOnScreen <= SHOW_DENOISED_SPECULAR )
                result = ApplyTonemap( result * gExposure );
            else if( gOnScreen != SHOW_BASE_COLOR )
                result = Color::FromSrgb( result ); // for LDR stuff
        }
    }

    // Dithering
    Rng::Hash::Initialize( pixelPos, gFrameIndex );

    float rnd = Rng::Hash::GetFloat( );
    result += ( rnd - 0.5 ) / ( gIsSrgb ? 256.0 : 1024.0 );

    // Split screen - vertical line
    float verticalLine = saturate( 1.0 - abs( pixelUv.x - gSeparator ) * gOutputSize.x / 3.5 );
    verticalLine = saturate( verticalLine / 0.5 );
    verticalLine *= float( gSeparator != 0.0 );

    const float3 nvColor = float3( 118.0, 185.0, 0.0 ) / 255.0;
    result = lerp( result, nvColor * verticalLine, verticalLine );

    // Validation layer
    if( gValidation )
    {
        float4 validation = gIn_Validation.SampleLevel( gNearestClamp, pixelUv * gRectSize * gInvRenderSize, 0 );
        validation.xyz = Color::FromSrgb( validation.xyz ); // cancels "ToSrgb"
        result = lerp( result, validation.xyz, validation.w );
    }

    // Debug
    #if( USE_TAA_DEBUG == 1 )
        result = gIn_PostAA[ pixelPos ].w;
    #endif

    // Apply transfer to maintain same behavior for HDR- & sRGB- swapchains
    if( gIsSrgb )
        result = Color::ToSrgb( saturate( result ) );

    // Output
    gOut_Final[ pixelPos ] = result;
}