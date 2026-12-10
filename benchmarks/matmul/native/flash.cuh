/***************************************************************************
 * Copyright 2023 The FLash-LLM Authors. All rights reserved.
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 * http://www.apache.org/licenses/LICENSE-2.0
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 ***************************************************************************/

// Derived from the pinned Apache-2.0 Flash-LLM kernel. See vendor/flash_llm.
#pragma once

// Required device helpers retained from the pinned upstream SpMM_Kernel.cuh.
template<typename TilingConfig>
__device__ __forceinline__ void SpMM_InitSharedMemory(half* __restrict__ SharedPTR)
{
    int lane_id = threadIdx.x % WARP_SIZE;
    int warp_id = threadIdx.x / WARP_SIZE;
    //
    static_assert(TilingConfig::TILE_M % TilingConfig::BLOCK_WARPS == 0,
                  "TILE_M must be an integer multiple to BLOCK_WARPS");
    constexpr int RowsPerWarp = TilingConfig::TILE_M / TilingConfig::BLOCK_WARPS;
    //
    static_assert(TILE_K == 64, "For now, TILE_K is assumed to be 64.\n");
    const int StartRowNum         = warp_id * RowsPerWarp;
    half*     SharedPTR_PerThread = SharedPTR + StartRowNum * TILE_K + HALF_PER_128B * lane_id;
    //
    static_assert(RowsPerWarp % (WARP_SIZE * HALF_PER_128B / TILE_K) == 0,
                  "RowsPerWarp%(WARP_SIZE*HALF_PER_128B/TILE_K) should be 0\n");
    constexpr int ITERATIONS_PER_THREAD = RowsPerWarp / (WARP_SIZE * HALF_PER_128B / TILE_K);
#pragma unroll
    for (int i = 0; i < ITERATIONS_PER_THREAD; i++) {
        cp_async_ignore_src<16>(SharedPTR_PerThread, (half*)NULL);
        SharedPTR_PerThread += WARP_SIZE * HALF_PER_128B;
    }
}

template<class C,class S,int Stage>
__device__ __forceinline__ void CodeQCopyFromGlobalToReg(
    uint32_t* r1,uint32_t* n1,const uint16_t* p1,const uint8_t* q1,int count1,
    uint32_t* r2,uint32_t* n2,const uint16_t* p2,const uint8_t* q2,int count2,
    const uint32_t* lut) {
    const int tid=threadIdx.x,nt=C::BLOCK_THREADS;
    *n1=count1/nt+(tid<count1%nt);
    *n2=C::TILE_M==256 ? count2/nt+(tid<count2%nt) : 0;
    int count=C::TILE_M==256?max(count1,count2):count1;
    #pragma unroll
    for(int i=0;i<S::NUM_REG_FOR_SPARSE_KERNEL/4;++i){
        int index=tid+i*nt;
        if(index>=count)break;
        if(index<count1){
            uint2 pos=reinterpret_cast<const uint2*>(p1)[index];
            uint32_t codes=reinterpret_cast<const uint16_t*>(q1)[index];
            #pragma unroll
            for(int j=0;j<4;++j){
                uint32_t p=(j<2?pos.x:pos.y)>>(16*(j%2));
                uint32_t code=(codes>>(4*j))&15;
                r1[4*i+j]=((p&65535)<<16)|(Stage==0?lut[code]:code);
            }
        }
        if(C::TILE_M==256 && index<count2){
            uint2 pos=reinterpret_cast<const uint2*>(p2)[index];
            uint32_t codes=reinterpret_cast<const uint16_t*>(q2)[index];
            #pragma unroll
            for(int j=0;j<4;++j){
                uint32_t p=(j<2?pos.x:pos.y)>>(16*(j%2));
                uint32_t code=(codes>>(4*j))&15;
                r2[4*i+j]=((p&65535)<<16)|(Stage==0?lut[code]:code);
            }
        }
    }
}

template<class C,class S,int Stage>
__device__ __forceinline__ void CodeQDecompressFromRegisterToShared(
    half* out1,const uint32_t* r1,uint32_t n1,
    half* out2,const uint32_t* r2,uint32_t n2,const uint32_t* lut){
    int count=C::TILE_M==256?max(n1,n2):n1;
    #pragma unroll
    for(int i=0;i<S::NUM_REG_FOR_SPARSE_KERNEL/4;++i){
        if(i>=count)break;
        if(i<n1){
            #pragma unroll
            for(int j=0;j<4;++j){
                uint32_t word=r1[4*i+j];
                uint16_t bits=Stage==0?uint16_t(word):uint16_t(lut[word&15]);
                out1[word>>16]=__ushort_as_half(bits);
            }
        }
        if(C::TILE_M==256 && i<n2){
            #pragma unroll
            for(int j=0;j<4;++j){
                uint32_t word=r2[4*i+j];
                uint16_t bits=Stage==0?uint16_t(word):uint16_t(lut[word&15]);
                out2[word>>16]=__ushort_as_half(bits);
            }
        }
    }
}
template<typename TilingConfig, typename SparseKernelConfig, int DecodeStage>
__global__ void SpMM_CodeQ(const half*  A,
                            const uint8_t* Codes,
                            const uint16_t* Positions,
                            const half* LUT,
                            const int*   TileOffsets,
                            const half*  B,
                            half*        Reduction_Workspace,
                            const int    M_Global,
                            const int    N_Global,
                            const int    K_Global,
                            int          Split_K)
{
    //
    const int BatchID     = blockIdx.y / (M_Global / TilingConfig::TILE_M);
    const int IsLastBatch = (BatchID == (Split_K - 1));
    const int x           = blockIdx.x;
    const int y           = blockIdx.y % (M_Global / TilingConfig::TILE_M);
    //
    const int NumKBlock        = K_Global / TILE_K;  // assert (K_Global%TILE_K==0);
    const int AverageNumKBlock = (NumKBlock - 1) / Split_K + 1;
    const int RoundedKBlock    = AverageNumKBlock * Split_K;
    const int PaddingKBlock    = RoundedKBlock - NumKBlock;
    int       NumIter          = 0;
    if (IsLastBatch)
        NumIter = AverageNumKBlock - PaddingKBlock;
    else
        NumIter = AverageNumKBlock;
    //
    const int* TileOffsets_ThisBlock1 = nullptr;
    const int* TileOffsets_ThisBlock2 = nullptr;
    if (TilingConfig::TILE_M == 256) {
        TileOffsets_ThisBlock1 =
            TileOffsets + K_Global / TILE_K * y * 2
            + BatchID * AverageNumKBlock;  // Address for matrix A, taking SplitK into consideration
        TileOffsets_ThisBlock2 =
            TileOffsets + K_Global / TILE_K * (y * 2 + 1)
            + BatchID * AverageNumKBlock;  // Address for matrix A, taking SplitK into consideration
    }
    else {
        TileOffsets_ThisBlock1 = TileOffsets + K_Global / TILE_K * y + BatchID * AverageNumKBlock;
        TileOffsets_ThisBlock2 = TileOffsets_ThisBlock1;  // otherwise will cause problem when passing
                                                          // TileOffsets_ThisBlock2[0] to SpMM_CopyFromGlobalToReg()
    }
    //
    uint32_t Registers_GlobalToShared[SparseKernelConfig::NUM_REG_FOR_SPARSE_KERNEL];
    uint32_t NNZ_ThreadLocal1 = 0;
    uint32_t NNZ_ThreadLocal2 = 0;
    //
    // One 32-bit entry per code: distinct entries occupy distinct banks.
    __shared__ uint32_t codeq_lut[16];
    if(threadIdx.x<16)codeq_lut[threadIdx.x]=__half_as_ushort(LUT[threadIdx.x]);
    __syncthreads();
    extern __shared__ __align__(128) half smem[];  // at least be 128 Bytes aligned
    // Warp and lane identification.
    const unsigned int warpId       = threadIdx.x / WARP_SIZE;
    const int          Tile_Start_M = y * TilingConfig::TILE_M;
    const int          Tile_Start_N = x * TilingConfig::TILE_N;
    /////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
    /////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
    // Compute a grid of C matrix tiles in each warp.
    int Warp_i         = warpId / TilingConfig::BLOCK_COL_WARPS;
    int Warp_j         = warpId % TilingConfig::BLOCK_COL_WARPS;
    int warp_start_row = WARP_ROW_TENSORS * MMA_M * Warp_i;
    int warp_start_col = TilingConfig::WARP_COL_TENSORS * MMA_N * Warp_j;
    uint32_t __restrict__ a[WARP_ROW_TENSORS * 2][4];
    uint32_t __restrict__ b[TilingConfig::WARP_COL_TENSORS * 2][4];
    // copying B tile from GlobalMemory to SharedMemory
    const half* BTileGlobalPTR =
        B + Tile_Start_N * K_Global
        + BatchID * AverageNumKBlock * TILE_K;  // Address for matrix B, taking SplitK into consideration
    //
    int NNZ_ThisTile1 = TileOffsets_ThisBlock1[1] - TileOffsets_ThisBlock1[0];
    int NNZ_ThisTile2 = 0;
    if (TilingConfig::TILE_M == 256)
        NNZ_ThisTile2 = TileOffsets_ThisBlock2[1] - TileOffsets_ThisBlock2[0];
    // printf("NNZ_ThisTile: %d ", NNZ_ThisTile);
    //
    CodeQCopyFromGlobalToReg<TilingConfig, SparseKernelConfig, DecodeStage>(Registers_GlobalToShared,
                                                               &NNZ_ThreadLocal1,
                                                               Positions + 4 * (TileOffsets_ThisBlock1[0]), Codes + 2 * (TileOffsets_ThisBlock1[0]),
                                                               NNZ_ThisTile1,
                                                               Registers_GlobalToShared
                                                                   + SparseKernelConfig::NUM_REG_FOR_SPARSE_KERNEL / 2,
                                                               &NNZ_ThreadLocal2,
                                                               Positions + 4 * (TileOffsets_ThisBlock2[0]), Codes + 2 * (TileOffsets_ThisBlock2[0]),
                                                               NNZ_ThisTile2, codeq_lut);
    SpMM_InitSharedMemory<TilingConfig>(smem);
    cp_async_group_commit();
    CopyTileFromGlobalToShared_X_64<TilingConfig::TILE_N2, TilingConfig>(
        smem + TilingConfig::TILE_M * TILE_K, BTileGlobalPTR, K_Global);
    cp_async_group_commit();
    // Initilazing C Matrix to Zeros
    float c[WARP_ROW_TENSORS * TilingConfig::WARP_COL_TENSORS][REG_PER_C_TENSOR_16_16];
    for (int i = 0; i < WARP_ROW_TENSORS * TilingConfig::WARP_COL_TENSORS; i++)
        for (int j = 0; j < REG_PER_C_TENSOR_16_16; j++)
            c[i][j] = 0.0f;
    //
    cp_async_wait_group<1>();
    __syncthreads();
    CodeQDecompressFromRegisterToShared<TilingConfig, SparseKernelConfig, DecodeStage>(
        smem,
        Registers_GlobalToShared,
        NNZ_ThreadLocal1,
        smem + TilingConfig::TILE_M * TILE_K / 2,
        Registers_GlobalToShared + SparseKernelConfig::NUM_REG_FOR_SPARSE_KERNEL / 2,
        NNZ_ThreadLocal2, codeq_lut);
    //
    cp_async_wait_group<0>();
    __syncthreads();
    // Prefetch to reduce stall_long_sb
    int StartIndex_SparseTiles_Prefetch1 = TileOffsets_ThisBlock1[0 + 1];
    int NNZ_ThisTile_Prefetch1           = TileOffsets_ThisBlock1[0 + 2] - TileOffsets_ThisBlock1[0 + 1];
    int StartIndex_SparseTiles_Prefetch2 = 0;
    int NNZ_ThisTile_Prefetch2           = 0;
    if (TilingConfig::TILE_M == 256) {
        StartIndex_SparseTiles_Prefetch2 = TileOffsets_ThisBlock2[0 + 1];
        NNZ_ThisTile_Prefetch2           = TileOffsets_ThisBlock2[0 + 2] - TileOffsets_ThisBlock2[0 + 1];
    }
// Debug
// printf("NNZ_ThisTile_Prefetch: %d ", NNZ_ThisTile_Prefetch);
//
// Go through the global K dimension by a fixed step at a time.
// write buffer[1] first, read buffer[0] first
#pragma unroll(1)
    for (int tile_id_k = 0; tile_id_k < NumIter; tile_id_k++) {
        // Using the previous prefetched value
        int StartIndex_SparseTiles1 = StartIndex_SparseTiles_Prefetch1;
        int NNZ_ThisTile1           = NNZ_ThisTile_Prefetch1;
        int StartIndex_SparseTiles2 = 0;
        int NNZ_ThisTile2           = 0;
        if (TilingConfig::TILE_M == 256) {
            StartIndex_SparseTiles2 = StartIndex_SparseTiles_Prefetch2;
            NNZ_ThisTile2           = NNZ_ThisTile_Prefetch2;
        }
        //
        StartIndex_SparseTiles_Prefetch1 = TileOffsets_ThisBlock1[tile_id_k + 1 + 1];
        NNZ_ThisTile_Prefetch1 = TileOffsets_ThisBlock1[tile_id_k + 1 + 2] - TileOffsets_ThisBlock1[tile_id_k + 1 + 1];
        if (TilingConfig::TILE_M == 256) {
            StartIndex_SparseTiles_Prefetch2 = TileOffsets_ThisBlock2[tile_id_k + 1 + 1];
            NNZ_ThisTile_Prefetch2 =
                TileOffsets_ThisBlock2[tile_id_k + 1 + 2] - TileOffsets_ThisBlock2[tile_id_k + 1 + 1];
        }
        // copying B tile from GlobalMemory to SharedMemory
        BTileGlobalPTR = B + Tile_Start_N * K_Global + BatchID * AverageNumKBlock * TILE_K + ((tile_id_k + 1) * TILE_K);
        // double buffer
        half* __restrict__ smem_write_PTR = smem;
        half* __restrict__ smem_read_PTR  = smem;
        smem_write_PTR = smem + ((tile_id_k + 1) % 2) * (TilingConfig::TILE_M * TILE_K + TILE_K * TilingConfig::TILE_N);
        smem_read_PTR  = smem + ((tile_id_k) % 2) * (TilingConfig::TILE_M * TILE_K + TILE_K * TilingConfig::TILE_N);
        //
        bool GlobalCopy = (tile_id_k + 1) < NumIter;

        SpMM_InitSharedMemory<TilingConfig>(smem_write_PTR);
        cp_async_group_commit();
        CodeQCopyFromGlobalToReg<TilingConfig, SparseKernelConfig, DecodeStage>(
            Registers_GlobalToShared,
            &NNZ_ThreadLocal1,
            Positions + 4 * (StartIndex_SparseTiles1), Codes + 2 * (StartIndex_SparseTiles1),
            NNZ_ThisTile1,
            Registers_GlobalToShared + SparseKernelConfig::NUM_REG_FOR_SPARSE_KERNEL / 2,
            &NNZ_ThreadLocal2,
            Positions + 4 * (StartIndex_SparseTiles2), Codes + 2 * (StartIndex_SparseTiles2),
            NNZ_ThisTile2, codeq_lut);

        // Copying B Tile
        CopyTileFromGlobalToShared_X_64<TilingConfig::TILE_N2, TilingConfig>(
            smem_write_PTR + TilingConfig::TILE_M * TILE_K, BTileGlobalPTR, K_Global, GlobalCopy);
        cp_async_group_commit();

        // only used for kernel pipeline analysis
        // SpMM_CopyFromGlobalToShared<TilingConfig, SparseKernelConfig>
        //               ( threadIdx.x,
        //                 smem_write_PTR,
        //                 Registers_GlobalToShared,
        //                 &NNZ_ThreadLocal1,
        //                 Compressed_A+StartIndex_SparseTiles1,
        //                 NNZ_ThisTile1,
        //                 Registers_GlobalToShared+SparseKernelConfig::NUM_REG_FOR_SPARSE_KERNEL/2,
        //                 &NNZ_ThreadLocal2,
        //                 Compressed_A+StartIndex_SparseTiles2,
        //                 NNZ_ThisTile2, codeq_lut);

        PipelinedCoreComputations<TilingConfig>(c, a, b, smem_read_PTR, warp_start_row, warp_start_col);
        //

        cp_async_wait_group<1>();
        __syncthreads();  // Sync to ensure the completion of stage 2, but the asyncopy of Tile_B may not finished yet
        CodeQDecompressFromRegisterToShared<TilingConfig, SparseKernelConfig, DecodeStage>(
            smem_write_PTR,
            Registers_GlobalToShared,
            NNZ_ThreadLocal1,
            smem_write_PTR + TilingConfig::TILE_M * TILE_K / 2,
            Registers_GlobalToShared + SparseKernelConfig::NUM_REG_FOR_SPARSE_KERNEL / 2,
            NNZ_ThreadLocal2, codeq_lut);
        cp_async_wait_group<0>();  // Sync to ensure the completion of Loading B to shared memory
        __syncthreads();
    }
    /////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
    /////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////
    // Store the C fragments to shared memory.
    float(*smem_CFrag)[TilingConfig::TILE_M + PADDING_SHARED_MEM_FOR_C] =
        reinterpret_cast<float(*)[TilingConfig::TILE_M + PADDING_SHARED_MEM_FOR_C]>(smem);
    StoreToSharedMemoryFromRegister<TilingConfig>(smem_CFrag, c);
    __syncthreads();
    // Now that shared memory contains all the D tiles, stream them to global memory.
    half* BlockGlobalPTR =
        Reduction_Workspace + BatchID * (M_Global * N_Global) + Tile_Start_M + Tile_Start_N * M_Global;
#pragma unroll
    for (int i = warpId; i < TilingConfig::TILE_N2; i += TilingConfig::BLOCK_WARPS)  // i-th column
#pragma unroll
        for (int j = threadIdx.x % WARP_SIZE; j < TilingConfig::TILE_M; j += WARP_SIZE)  // j-th row
            BlockGlobalPTR[j + i * M_Global] = __float2half_rn((*(smem_CFrag + i))[j]);
}
