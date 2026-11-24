#pragma once
#ifndef __prime_field
#define __prime_field

//#include <boost/multiprecision/cpp_int.hpp>
//#include <boost/random.hpp>
#include "infrastructure/constants.h"
#include <cassert>
#include <vector>
#include <memory>
#include <cstring>

//using namespace boost::multiprecision;
//using namespace boost::random;

namespace prime_field
{
    //extern int512_t mod;
    extern bool initialized;
    //extern independent_bits_engine<mt19937, 256, cpp_int> gen;

    extern const unsigned long long mod;

    void init();
    void init_random();
    inline unsigned long long myMod(unsigned long long x)
    {
        return (x >> 61) + (x & mod);
    }
    inline unsigned long long mymult(const unsigned long long x, const unsigned long long y)
    {
        __uint128_t p = (__uint128_t)x * y;
        unsigned long long lo = (unsigned long long)(p & mod), hi = (unsigned long long)(p >> 61);
        unsigned long long r = lo + hi;
        if (r >= mod) r -= mod;
        return r;
    }

    /*
    This defines a field
    */
    class field_element
    {
    private:
    public:
        unsigned long long img, real;
        std::unique_ptr<char[]> bit_stream()
        {
            char* p = new char[sizeof(field_element)];
            memcpy(p, this, sizeof(field_element));
            return std::unique_ptr<char[]>(p);
        }

        int size() {return sizeof(field_element);}

        inline field_element()
        {
            real = 0;
            img = 0;
        }
        inline field_element(const unsigned long long x)
        {
            real = x % mod;
            img = 0;
        }

        inline field_element operator + (const field_element &b) const
        {
            field_element ret;
            ret.img = b.img + img;
            ret.real = b.real + real;
            if(mod <= ret.img)
                ret.img = ret.img - mod;
            if(mod <= ret.real)
                ret.real = ret.real - mod;
            return ret;
        }
        inline field_element operator * (const field_element &b) const
        {
            field_element ret;
            auto all_prod = mymult(img + real, b.img + b.real); //at most 6 * mod
            //unsigned long long ac, bd;
            //mymult_2vec(real, b.real, img, b.img, ac, bd);
            auto ac = mymult(real, b.real), bd = mymult(img, b.img); //at most 1.x * mod
            auto nac = ac;
            if(bd >= mod)
                bd -= mod;
            if(nac >= mod)
                nac -= mod;
            nac ^= mod; //negate
            bd ^= mod; //negate

            auto t_img = all_prod + nac + bd; //at most 8 * mod
            t_img = myMod(t_img);
            if(t_img >= mod)
                t_img -= mod;
            ret.img = t_img;
            auto t_real = ac + bd;

            while(t_real >= mod)
                t_real -= mod;
            ret.real = t_real;
            return ret;
        }
        inline field_element operator - (const field_element &b) const
        {
            field_element ret;
            auto tmp_r = b.real ^ mod; //tmp_r == -b.real is true in this prime field
            auto tmp_i = b.img ^ mod; //same as above
            ret.real = real + tmp_r;
            ret.img = img + tmp_i;
            if(ret.real >= mod)
                ret.real -= mod;
            if(ret.img >= mod)
                ret.img -= mod;

            return ret;
        }
        inline field_element operator - () const
        {
            field_element ret;
            ret.real = (mod - real) % mod; // do modular in case real = 0
            ret.img = (mod - img) % mod;
            return ret;
        }

        bool operator == (const field_element &b) const;
        bool operator != (const field_element &b) const;
    };


    const int __max_order = 62;
    field_element get_root_of_unity(int order); //return a root of unity with order 2^[order]
    field_element random_real_only();
    field_element random();
    field_element fast_pow(field_element x, __uint128_t p);
    field_element inv(field_element x);
    double self_speed_test_mult(int repeat);
    double self_speed_test_add(int repeat);
}
#endif
