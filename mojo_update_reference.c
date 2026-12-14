// Adapted from Mojolearn src/training/checks/optimizer.mojo, Copyright 2026 Andrew Hendel.
// Apache-2.0. See mojolearn-LICENSE and mojolearn-NOTICE.
// Changes: synthetic cells, a 100-step sequence and a binary G3 input mode. SoftFloat 3e.
#include <stdio.h>
#include <stdint.h>
#include <string.h>
#include "softfloat.h"

typedef float32_t F;
static F fp(float x) {
    F w;
    memcpy(&w.v, &x, sizeof(w.v));
    return w;
}
static F power(F x, int n) {
    F y = fp(1);
    for (; n; n >>= 1) {
        if (n & 1) y = f32_mul(y, x);
        x = f32_mul(x, x);
    }
    return y;
}
static void emit(F x) {
    printf("%08x\n", (unsigned)x.v);
}
int main(int argc, char **argv) {
    int real = argc == 3 && !strcmp(argv[2], "g3");
    int sequential = argc == 3 && !strcmp(argv[2], "sequence");
    F ws[1024], ms[1024], vs[1024];
    softfloat_roundingMode = softfloat_round_near_even;
    F a = fp(.9f), b = fp(.99f), lr = fp(.0005f), eps = fp(1.e-6f);
    F c = f32_sub(fp(1), a), d = f32_sub(fp(1), b);
    F decay = f32_sub(fp(1), f32_mul(lr, fp(.01f)));
    for (int t = 1; t <= (sequential ? 100 : 51); t += (sequential ? 1 : 50)) {
        F step = f32_div(lr, f32_sub(fp(1), power(a,t)));
        F bc = f32_sqrt(f32_sub(fp(1), power(b,t)));
        if (!real) {
            emit(a); emit(b); emit(c); emit(d); emit(step); emit(bc); emit(decay); emit(eps);
        }
        step.v ^= 0x80000000u;
        for (int i = 0; i < (real ? 196*1024 : 1024); i++) {
            F w = fp((i - 512) / 1024.f);
            int j = sequential ? (i + 1024 - 7*(t-1))%1024 : i;
            F g = fp((((j*157+512)%1025)-512)/512.f);
            if (j < 2) g = fp(1-j);
            F m = fp(t == 1 ? 0.f : (i-510)/2048.f);
            F v = fp(t == 1 ? 0.f : (i+1)/16384.f);
            if (sequential && t > 1) {
                w = ws[i]; m = ms[i]; v = vs[i];
            }
            if (real) {
                if (fread(&w.v,4,1,stdin)!=1 || fread(&g.v,4,1,stdin)!=1) return 1;
            } else {
                emit(w); emit(m); emit(v); emit(g);
            }
            m = f32_mulAdd(c, g, f32_mul(a,m));
            v = f32_mulAdd(d, f32_mul(g,g), f32_mul(b,v));
            F s = f32_sqrt(v), sd = f32_div(s,bc);
            F dn = f32_add(sd,eps), q = f32_div(m,dn);
            if (real) {
                F out[] = {m,v,s,sd,dn,q,f32_mulAdd(step,q,f32_mul(w,decay)),f32_mulAdd(step,q,fp(0))};
                for (int j = 0; j < 8; ++j) {
                    if (fwrite(&out[j].v,4,1,stdout)!=1) return 1;
                }
                continue;
            }
            emit(m); emit(v); emit(s); emit(sd); emit(dn); emit(q);
            ws[i] = f32_mulAdd(step,q,f32_mul(w,decay));
            ms[i] = m; vs[i] = v;
            emit(ws[i]);
            emit(f32_mulAdd(step,q,fp(0)));
        }
        if (real) return getchar()!=EOF || ferror(stdin) || ferror(stdout);
    }
    return ferror(stdout);
}
