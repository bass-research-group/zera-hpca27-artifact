pragma circom 2.2.0;
include "sha256.circom";

/*
template Main(nBits) {
    signal input in[nBits];
    signal input out[256];

    component sha256 = Sha256(nBits);
    for (var i = 0; i < nBits; i++) {
        sha256.in[i] <== in[i];
    }
    for (var i = 0; i < 256; i++) {
        out[i] === sha256.out[i];
    }
}

component main {public [out]} = Main(256);
*/
component main = Sha256(1024);