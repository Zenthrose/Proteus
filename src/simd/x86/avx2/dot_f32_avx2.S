/* hand-written AVX2 + FMA dot product.
 * float dot(const float *a /rdi/, const float *b /rsi/, int n /edx/)
 * Four independent accumulators: FMA latency is ~4 cycles, so one or two
 * accumulators leave the unit idle. 32 floats per loop trip. */
    .text
    .globl  mh_dot_f32_avx2
    .type   mh_dot_f32_avx2, @function
    .p2align 4
mh_dot_f32_avx2:
    vxorps      %ymm0, %ymm0, %ymm0
    vxorps      %ymm1, %ymm1, %ymm1
    vxorps      %ymm2, %ymm2, %ymm2
    vxorps      %ymm3, %ymm3, %ymm3
    xorl        %eax, %eax
    movl        %edx, %ecx
    shrl        $5, %ecx                     /* n / 32 */
    jz          .Ltail

    .p2align 4
.Lloop32:
    vmovups      (%rdi,%rax,4), %ymm4
    vfmadd231ps  (%rsi,%rax,4), %ymm4, %ymm0
    vmovups      32(%rdi,%rax,4), %ymm5
    vfmadd231ps  32(%rsi,%rax,4), %ymm5, %ymm1
    vmovups      64(%rdi,%rax,4), %ymm6
    vfmadd231ps  64(%rsi,%rax,4), %ymm6, %ymm2
    vmovups      96(%rdi,%rax,4), %ymm7
    vfmadd231ps  96(%rsi,%rax,4), %ymm7, %ymm3
    addq        $32, %rax
    decl        %ecx
    jnz         .Lloop32

    vaddps      %ymm1, %ymm0, %ymm0
    vaddps      %ymm3, %ymm2, %ymm2
    vaddps      %ymm2, %ymm0, %ymm0

.Ltail:
    /* horizontal sum: no vhaddps, it is two uops on Intel */
    vextractf128 $1, %ymm0, %xmm1
    vaddps      %xmm1, %xmm0, %xmm0
    vshufps     $0x4E, %xmm0, %xmm0, %xmm1
    vaddps      %xmm1, %xmm0, %xmm0
    vshufps     $0xB1, %xmm0, %xmm0, %xmm1
    vaddss      %xmm1, %xmm0, %xmm0

    movl        %edx, %ecx
    andl        $31, %ecx                    /* remaining 0..31 floats */
    jz          .Ldone
    .p2align 4
.Ltail1:
    vmovss      (%rdi,%rax,4), %xmm2
    vmulss      (%rsi,%rax,4), %xmm2, %xmm2
    vaddss      %xmm2, %xmm0, %xmm0
    incq        %rax
    decl        %ecx
    jnz         .Ltail1

.Ldone:
    /* the rest of the program is compiled without AVX; leaving the upper YMM
     * state dirty would cost a transition penalty on every call */
    vzeroupper
    ret
    .size   mh_dot_f32_avx2, .-mh_dot_f32_avx2

    .section .note.GNU-stack,"",@progbits
