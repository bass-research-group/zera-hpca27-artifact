#include "linear_gkr/prover.h"
#include <iostream>
#include <utility>
#include <vector>
#include "infrastructure/my_hhash.h"
#include "infrastructure/constants.h"
#include "infrastructure/RS_polynomial.h"
#include "infrastructure/utility.h"
#include <queue>
#include <cstring>
#include "zera_cilk.h"

prime_field::field_element from_string(const char* str)
{
	prime_field::field_element ret = prime_field::field_element(0);
	int len = strlen(str);
	for(int i = 0; i < len; ++i)
	{
		int digit = str[i] - '0';
		ret = ret * prime_field::field_element(10) + prime_field::field_element(digit);
	}
	return ret;
}
prime_field::field_element inv_2;
void zk_prover::get_circuit(layered_circuit &from_verifier)
{
	C = &from_verifier;
	inv_2 = prime_field::inv(prime_field::field_element(2));
}

prime_field::field_element zk_prover::V_res(const prime_field::field_element* one_minus_r_0, const prime_field::field_element* r_0, const prime_field::field_element* output_raw, int r_0_size, int output_size)
{
	std::chrono::high_resolution_clock::time_point t0 = std::chrono::high_resolution_clock::now();
	prime_field::field_element *output;
	output = new prime_field::field_element[output_size];
	for(int i = 0; i < output_size; ++i)
		output[i] = output_raw[i];
	for(int i = 0; i < r_0_size; ++i)
	{
		int half = output_size >> 1;
		tapir_deferred_sync cilk_gpu_for(size_t j = 0; j < (size_t)half; j++)
		{
			output[j] = (output[j << 1] * one_minus_r_0[i] + output[j << 1 | 1] * r_0[i]);
		}
		sync_current_stream();
		output_size >>= 1;
	}
	std::chrono::high_resolution_clock::time_point t1 = std::chrono::high_resolution_clock::now();

	std::chrono::duration<double> time_span = std::chrono::duration_cast<std::chrono::duration<double>>(t1 - t0);
	total_time += time_span.count();
	prime_field::field_element res = output[0];
	delete[] output;
	return res;
}

prime_field::field_element* zk_prover::evaluate()
{
	std::chrono::high_resolution_clock::time_point t0 = std::chrono::high_resolution_clock::now();
	for(int i = 0; i < (1 << C -> circuit[0].bit_length); ++i)
	{
		int g, u, ty;
		g = i;
		u = C -> circuit[0].gates[g].u;
		ty = C -> circuit[0].gates[g].ty;
		assert(ty == 3 || ty == 2);
	}
	assert(C -> total_depth < 1000000);
	for(int i = 1; i < C -> total_depth; ++i)
	{
		circuit_value[i] = new prime_field::field_element[(1 << C -> circuit[i].bit_length)];
		for(int j = 0; j < (1 << C -> circuit[i].bit_length); ++j)
		{
			int g, u, v, ty;
			g = j;
			ty = C -> circuit[i].gates[g].ty;
			u = C -> circuit[i].gates[g].u;
			v = C -> circuit[i].gates[g].v;
			if(ty == 0)
				circuit_value[i][g] = circuit_value[i - 1][u] + circuit_value[i - 1][v];
			else if(ty == 1)
			{
				assert(u >= 0 && u < ((1 << C -> circuit[i - 1].bit_length)));
				assert(v >= 0 && v < ((1 << C -> circuit[i - 1].bit_length)));
				circuit_value[i][g] = circuit_value[i - 1][u] * circuit_value[i - 1][v];
			}
			else if(ty == 2)
				circuit_value[i][g] = prime_field::field_element(0);
			else if(ty == 3)
				circuit_value[i][g] = prime_field::field_element(u);
			else if(ty == 4)
				circuit_value[i][g] = circuit_value[i - 1][u];
			else if(ty == 5)
			{
				circuit_value[i][g] = prime_field::field_element(0);
				for(int k = u; k < v; ++k)
					circuit_value[i][g] = circuit_value[i][g] + circuit_value[i - 1][k];
			}
			else if(ty == 6)
				circuit_value[i][g] = prime_field::field_element(1) - circuit_value[i - 1][u];
			else if(ty == 7)
				circuit_value[i][g] = circuit_value[i - 1][u] - circuit_value[i - 1][v];
			else if(ty == 8)
			{
				auto &x = circuit_value[i - 1][u], &y = circuit_value[i - 1][v];
				circuit_value[i][g] = x + y - prime_field::field_element(2) * x * y;
			}
			else if(ty == 9)
			{
				assert(u >= 0 && u < ((1 << C -> circuit[i - 1].bit_length)));
				assert(v >= 0 && v < ((1 << C -> circuit[i - 1].bit_length)));
				auto &x = circuit_value[i - 1][u], &y = circuit_value[i - 1][v];
				circuit_value[i][g] = y - x * y;
			}
			else if(ty == 10)
				circuit_value[i][g] = circuit_value[i - 1][u];
			else if(ty == 12)
			{
				circuit_value[i][g] = prime_field::field_element(0);
				assert(v - u + 1 <= 60);
				for(int k = u; k <= v; ++k)
					circuit_value[i][g] = circuit_value[i][g] + circuit_value[i - 1][k] * prime_field::field_element(1ULL << (k - u));
			}
			else if(ty == 13)
			{
				assert(u == v);
				assert(u >= 0 && u < ((1 << C -> circuit[i - 1].bit_length)));
				circuit_value[i][g] = circuit_value[i - 1][u] * (prime_field::field_element(1) - circuit_value[i - 1][v]);
			}
			else if(ty == 14)
			{
				circuit_value[i][g] = prime_field::field_element(0);
				for(int k = 0; k < C -> circuit[i].gates[g].parameter_length; ++k)
				{
					prime_field::field_element weight = C -> circuit[i].gates[g].weight[k];
					long long idx = C -> circuit[i].gates[g].src[k];
					circuit_value[i][g] = circuit_value[i][g] + circuit_value[i - 1][idx] * weight;
				}
			}
			else
				assert(false);
		}
	}

	std::chrono::high_resolution_clock::time_point t1 = std::chrono::high_resolution_clock::now();

	std::chrono::duration<double> time_span = std::chrono::duration_cast<std::chrono::duration<double>>(t1 - t0);
	std::cerr << "total evaluation time: " << time_span.count() << " seconds." << std::endl;
	return circuit_value[C -> total_depth - 1];
}

void zk_prover::get_witness(prime_field::field_element *inputs, int N)
{
	circuit_value[0] = new prime_field::field_element[(1 << C -> circuit[0].bit_length)];
	for(int i = 0; i < N; ++i)
		circuit_value[0][i] = inputs[i];
}


void zk_prover::sumcheck_init(int layer_id, int bit_length_g, int bit_length_u, int bit_length_v, 
	const prime_field::field_element &a, const prime_field::field_element &b, 
	const prime_field::field_element* R_0, const prime_field::field_element* R_1,
	prime_field::field_element* o_r_0, prime_field::field_element *o_r_1)
{
	r_0 = R_0;
	r_1 = R_1;
	alpha = a;
	beta = b;
	sumcheck_layer_id = layer_id;
	length_g = bit_length_g;
	length_u = bit_length_u;
	length_v = bit_length_v;
	one_minus_r_0 = o_r_0;
	one_minus_r_1 = o_r_1;
}

linear_poly *V_mult_add_new, *addV_array_new, *add_mult_sum_new;
bool gate_meet[15];
quadratic_poly *rets_prev, *rets_cur;
void zk_prover::init_array(int max_bit_length)
{
	memset(gate_meet, 0, sizeof(bool) * 15);
	int half_length = (max_bit_length >> 1) + 1;
	beta_g_r0_fhalf = new prime_field::field_element[(1 << half_length)];
	beta_g_r0_shalf = new prime_field::field_element[(1 << half_length)];
	beta_g_r1_fhalf = new prime_field::field_element[(1 << half_length)];
	beta_g_r1_shalf = new prime_field::field_element[(1 << half_length)];
	beta_u_fhalf = new prime_field::field_element[(1 << half_length)];
	beta_u_shalf = new prime_field::field_element[(1 << half_length)];
	add_mult_sum = new linear_poly[1 << max_bit_length];
	V_mult_add = new linear_poly[1 << max_bit_length];
	addV_array = new linear_poly[1 << max_bit_length];
	V_mult_add_new = new linear_poly[1 << max_bit_length];
	addV_array_new = new linear_poly[1 << max_bit_length];
	add_mult_sum_new = new linear_poly[1 << max_bit_length];
	rets_prev  = new quadratic_poly[1 << max_bit_length];
	rets_cur = new quadratic_poly[1 << max_bit_length];
}

void zk_prover::delete_self()
{
	delete[] add_mult_sum;
	delete[] V_mult_add;
	delete[] addV_array;
	delete[] V_mult_add_new;
	delete[] addV_array_new;
	delete[] add_mult_sum_new;

	delete[] beta_g_r0_fhalf;
	delete[] beta_g_r0_shalf;
	delete[] beta_g_r1_fhalf;
	delete[] beta_g_r1_shalf;
	delete[] beta_u_fhalf;
	delete[] beta_u_shalf;

	delete[] rets_prev;
	delete[] rets_cur;
	for(int i = 0; i < C -> total_depth; ++i)
		delete[] circuit_value[i];
}

zk_prover::~zk_prover()
{
}


void zk_prover::sumcheck_phase1_init()
{
	std::chrono::high_resolution_clock::time_point t0 = std::chrono::high_resolution_clock::now();
	total_uv = (1 << C -> circuit[sumcheck_layer_id - 1].bit_length);
	prime_field::field_element zero = prime_field::field_element(0);

	ctimer_t ct; ctimer_start(&ct);
	{
		auto *cv = circuit_value[sumcheck_layer_id - 1];
		auto *vm = V_mult_add;
		auto *av = addV_array;
		auto *ms = add_mult_sum;
		tapir_deferred_sync cilk_gpu_for(size_t i = 0; i < (size_t)total_uv; i++)
		{
			vm[i] = cv[i];
			av[i].a = zero; av[i].b = zero;
			ms[i].a = zero; ms[i].b = zero;
		}
		sync_current_stream();
	}
	cat_accum(TC_MAP, ct);

	ctimer_start(&ct);
	beta_g_r0_fhalf[0] = alpha;
	beta_g_r1_fhalf[0] = beta;
	beta_g_r0_shalf[0] = prime_field::field_element(1);
	beta_g_r1_shalf[0] = prime_field::field_element(1);

	int first_half = length_g >> 1, second_half = length_g - first_half;

	for(int i = 0; i < first_half; ++i)
		for(int j = 0; j < (1 << i); ++j)
		{
			beta_g_r0_fhalf[j | (1 << i)] = beta_g_r0_fhalf[j] * r_0[i];
			beta_g_r0_fhalf[j] = beta_g_r0_fhalf[j] * one_minus_r_0[i];
			beta_g_r1_fhalf[j | (1 << i)] = beta_g_r1_fhalf[j] * r_1[i];
			beta_g_r1_fhalf[j] = beta_g_r1_fhalf[j] * one_minus_r_1[i];
		}

	for(int i = 0; i < second_half; ++i)
		for(int j = 0; j < (1 << i); ++j)
		{
			beta_g_r0_shalf[j | (1 << i)] = beta_g_r0_shalf[j] * r_0[i + first_half];
			beta_g_r0_shalf[j] = beta_g_r0_shalf[j] * one_minus_r_0[i + first_half];
			beta_g_r1_shalf[j | (1 << i)] = beta_g_r1_shalf[j] * r_1[i + first_half];
			beta_g_r1_shalf[j] = beta_g_r1_shalf[j] * one_minus_r_1[i + first_half];
		}
	cat_accum(TC_OTHER, ct);

	int mask_fhalf = (1 << first_half) - 1;
	int num_gates = 1 << length_g;

	prime_field::field_element *intermediates0 = new prime_field::field_element[num_gates];
	prime_field::field_element *intermediates1 = new prime_field::field_element[num_gates];

	ctimer_start(&ct);
	{
		auto *gates = C -> circuit[sumcheck_layer_id].gates;
		auto *cv = circuit_value[sumcheck_layer_id - 1];
		auto *bgr0f = beta_g_r0_fhalf, *bgr0s = beta_g_r0_shalf;
		auto *bgr1f = beta_g_r1_fhalf, *bgr1s = beta_g_r1_shalf;
		int fh = first_half, mfh = mask_fhalf;
		tapir_deferred_sync cilk_gpu_for(size_t gi = 0; gi < (size_t)num_gates; gi++)
		{
			int i = (int)gi;
			int u = gates[i].u;
			int v = gates[i].v;
			auto tmp = bgr0f[i & mfh] * bgr0s[i >> fh] + bgr1f[i & mfh] * bgr1s[i >> fh];
			switch(gates[i].ty)
			{
				case 0: intermediates0[i] = cv[v] * tmp; intermediates1[i] = tmp; break;
				case 1: intermediates0[i] = cv[v] * tmp; break;
				case 5: case 12: case 14: intermediates1[i] = tmp; break;
				case 4: intermediates1[i] = bgr0f[u & mfh] * bgr0s[u >> fh] + bgr1f[u & mfh] * bgr1s[u >> fh]; break;
				case 6: intermediates1[i] = tmp; break;
				case 7: intermediates0[i] = cv[v] * tmp; intermediates1[i] = tmp; break;
				case 8: { auto tv = tmp * cv[v]; intermediates0[i] = tv; intermediates1[i] = tmp; break; }
				case 13: { auto tv = tmp * cv[v]; intermediates0[i] = tv; intermediates1[i] = tmp; break; }
				case 9: intermediates1[i] = tmp * cv[v]; break;
				case 10: intermediates0[i] = tmp; break;
				default: break;
			}
		}
		sync_current_stream();
	}
	cat_accum(TC_MAP, ct);

	ctimer_start(&ct);
	for(int i = 0; i < num_gates; ++i)
	{
		int u = C -> circuit[sumcheck_layer_id].gates[i].u;
		int v = C -> circuit[sumcheck_layer_id].gates[i].v;
		switch(C -> circuit[sumcheck_layer_id].gates[i].ty)
		{
			case 0:
				addV_array[u].b = addV_array[u].b + intermediates0[i];
				add_mult_sum[u].b = add_mult_sum[u].b + intermediates1[i];
				break;
			case 1:
				add_mult_sum[u].b = add_mult_sum[u].b + intermediates0[i];
				break;
			case 5:
				for(int j = u; j < v; ++j)
					add_mult_sum[j].b = add_mult_sum[j].b + intermediates1[i];
				break;
			case 12:
			{
				auto tmp = intermediates1[i];
				for(int j = u; j <= v; ++j)
				{
					add_mult_sum[j].b = add_mult_sum[j].b + tmp;
					tmp = tmp + tmp;
				}
				break;
			}
			case 14:
			{
				auto tmp = intermediates1[i];
				for(int j = 0; j < C -> circuit[sumcheck_layer_id].gates[i].parameter_length; ++j)
				{
					int src = C -> circuit[sumcheck_layer_id].gates[i].src[j];
					prime_field::field_element weight = C -> circuit[sumcheck_layer_id].gates[i].weight[j];
					add_mult_sum[src].b = add_mult_sum[src].b + weight * tmp;
				}
				break;
			}
			case 4:
				add_mult_sum[u].b = add_mult_sum[u].b + intermediates1[i];
				break;
			case 6:
				add_mult_sum[u].b = add_mult_sum[u].b - intermediates1[i];
				addV_array[u].b = addV_array[u].b + intermediates1[i];
				break;
			case 7:
				addV_array[u].b = addV_array[u].b - intermediates0[i];
				add_mult_sum[u].b = add_mult_sum[u].b + intermediates1[i];
				break;
			case 8:
				addV_array[u].b = addV_array[u].b + intermediates0[i];
				add_mult_sum[u].b = add_mult_sum[u].b + intermediates1[i] - intermediates0[i] - intermediates0[i];
				break;
			case 13:
				add_mult_sum[u].b = add_mult_sum[u].b - intermediates0[i] + intermediates1[i];
				break;
			case 9:
				addV_array[u].b = addV_array[u].b + intermediates1[i];
				add_mult_sum[u].b = add_mult_sum[u].b - intermediates1[i];
				break;
			case 10:
				add_mult_sum[u].b = add_mult_sum[u].b + intermediates0[i];
				break;
			default:
				break;
		}
	}
	cat_accum(TC_MAP_REDUCE, ct);

	delete[] intermediates0;
	delete[] intermediates1;
	
	std::chrono::high_resolution_clock::time_point t1 = std::chrono::high_resolution_clock::now();
	std::chrono::duration<double> time_span = std::chrono::duration_cast<std::chrono::duration<double>>(t1 - t0);
	total_time += time_span.count();
}


quadratic_poly zk_prover::sumcheck_phase1_update(prime_field::field_element previous_random, int current_bit)
{	
	std::chrono::high_resolution_clock::time_point t0 = std::chrono::high_resolution_clock::now();
	quadratic_poly ret = quadratic_poly(prime_field::field_element(0), prime_field::field_element(0), prime_field::field_element(0));
	int half = total_uv >> 1;

	ctimer_t ct; ctimer_start(&ct);
	FEReducer ra, rb, rc;
	{
		auto *vm = V_mult_add, *vmn = V_mult_add_new;
		auto *av = addV_array, *avn = addV_array_new;
		auto *ms = add_mult_sum, *msn = add_mult_sum_new;
		auto prev = previous_random;
		int bit = current_bit;
		cilk_gpu_for(size_t i = 0; i < (size_t)half; i++)
		{
			int g_zero = (int)(i << 1), g_one = (int)(i << 1 | 1);
			prime_field::field_element lva, lvb, laa, lab, lma, lmb;
			if(bit == 0)
			{
				lvb = vm[g_zero].b; lva = vm[g_one].b - lvb;
				lab = av[g_zero].b; laa = av[g_one].b - lab;
				lmb = ms[g_zero].b; lma = ms[g_one].b - lmb;
			}
			else
			{
				lvb = vm[g_zero].a * prev + vm[g_zero].b; lva = vm[g_one].a * prev + vm[g_one].b - lvb;
				lab = av[g_zero].a * prev + av[g_zero].b; laa = av[g_one].a * prev + av[g_one].b - lab;
				lmb = ms[g_zero].a * prev + ms[g_zero].b; lma = ms[g_one].a * prev + ms[g_one].b - lmb;
			}
			vmn[i].a = lva; vmn[i].b = lvb;
			avn[i].a = laa; avn[i].b = lab;
			msn[i].a = lma; msn[i].b = lmb;
			ra = ra + lma * lva;
			rb = rb + lma * lvb + lmb * lva + laa;
			rc = rc + lmb * lvb + lab;
		}
	}
	std::swap(V_mult_add, V_mult_add_new);
	std::swap(addV_array, addV_array_new);
	std::swap(add_mult_sum, add_mult_sum_new);
	ret.a = ra; ret.b = rb; ret.c = rc;
	total_uv >>= 1;
	cat_accum(TC_MAP_REDUCE, ct);

	std::chrono::high_resolution_clock::time_point t1 = std::chrono::high_resolution_clock::now();
	std::chrono::duration<double> time_span = std::chrono::duration_cast<std::chrono::duration<double>>(t1 - t0);
	total_time += time_span.count();
	return ret;
}


void zk_prover::sumcheck_phase2_init(prime_field::field_element previous_random, const prime_field::field_element* r_u, const prime_field::field_element* one_minus_r_u)
{
	std::chrono::high_resolution_clock::time_point t0 = std::chrono::high_resolution_clock::now();
	
	v_u = V_mult_add[0].eval(previous_random);

	int first_half = length_u >> 1, second_half = length_u - first_half;

	ctimer_t ct; ctimer_start(&ct);
	beta_u_fhalf[0] = prime_field::field_element(1);
	beta_u_shalf[0] = prime_field::field_element(1);
	for(int i = 0; i < first_half; ++i)
		for(int j = 0; j < (1 << i); ++j)
		{
			beta_u_fhalf[j | (1 << i)] = beta_u_fhalf[j] * r_u[i];
			beta_u_fhalf[j] = beta_u_fhalf[j] * one_minus_r_u[i];
		}

	for(int i = 0; i < second_half; ++i)
		for(int j = 0; j < (1 << i); ++j)
		{
			beta_u_shalf[j | (1 << i)] = beta_u_shalf[j] * r_u[i + first_half];
			beta_u_shalf[j] = beta_u_shalf[j] * one_minus_r_u[i + first_half];
		}

	int mask_fhalf = (1 << first_half) - 1;
	int first_g_half = (length_g >> 1);
	int mask_g_fhalf = (1 << (length_g >> 1)) - 1;
	
	total_uv = (1 << C -> circuit[sumcheck_layer_id - 1].bit_length);
	int total_g = (1 << C -> circuit[sumcheck_layer_id].bit_length);
	prime_field::field_element zero = prime_field::field_element(0);
	cat_accum(TC_OTHER, ct);

	ctimer_start(&ct);
	{
		auto *cv = circuit_value[sumcheck_layer_id - 1];
		auto *vm = V_mult_add;
		auto *av = addV_array;
		auto *ms = add_mult_sum;
		tapir_deferred_sync cilk_gpu_for(size_t i = 0; i < (size_t)total_uv; i++)
		{
			ms[i].a = zero; ms[i].b = zero;
			av[i].a = zero; av[i].b = zero;
			vm[i] = cv[i];
		}
		sync_current_stream();
	}
	cat_accum(TC_MAP, ct);

	prime_field::field_element *intermediates0 = new prime_field::field_element[total_g];
	prime_field::field_element *intermediates1 = new prime_field::field_element[total_g];

	ctimer_start(&ct);
	{
		auto *gates = C -> circuit[sumcheck_layer_id].gates;
		auto *buf = beta_u_fhalf, *bus = beta_u_shalf;
		auto *bgr0f = beta_g_r0_fhalf, *bgr0s = beta_g_r0_shalf;
		auto *bgr1f = beta_g_r1_fhalf, *bgr1s = beta_g_r1_shalf;
		int fh = first_half, mfh = mask_fhalf;
		int fhg = first_g_half, mfhg = mask_g_fhalf;
		auto vu_val = v_u;
		tapir_deferred_sync cilk_gpu_for(size_t gi = 0; gi < (size_t)total_g; gi++)
		{
			int i = (int)gi;
			int ty = gates[i].ty;
			int u = gates[i].u;
			int v = gates[i].v;
			auto tmp_g = bgr0f[i & mfhg] * bgr0s[i >> fhg] + bgr1f[i & mfhg] * bgr1s[i >> fhg];
			switch(ty)
			{
				case 1: { auto tmp_u = buf[u & mfh] * bus[u >> fh]; intermediates0[i] = tmp_g * tmp_u * vu_val; break; }
				case 0: { auto tu = buf[u & mfh] * bus[u >> fh]; auto tgu = tmp_g * tu; intermediates0[i] = tgu; intermediates1[i] = tgu * vu_val; break; }
				case 5: case 12: case 14: intermediates0[i] = tmp_g * vu_val; break;
				case 6: { auto tu = buf[u & mfh] * bus[u >> fh]; auto tgu = tmp_g * tu; intermediates0[i] = tgu - tgu * vu_val; break; }
				case 7: { auto tu = buf[u & mfh] * bus[u >> fh]; auto tmp = tmp_g * tu; intermediates0[i] = tmp; intermediates1[i] = tmp * vu_val; break; }
				case 8: { auto tu = buf[u & mfh] * bus[u >> fh]; auto tmp = tmp_g * tu; auto tv = tmp * vu_val; intermediates0[i] = tmp - tv - tv; intermediates1[i] = tv; break; }
				case 13: { auto tu = buf[u & mfh] * bus[u >> fh]; auto tmp = tmp_g * tu; intermediates0[i] = tmp * vu_val; break; }
				case 9: { auto tu = buf[u & mfh] * bus[u >> fh]; auto tmp = tmp_g * tu; intermediates0[i] = tmp - vu_val * tmp; break; }
				case 10: { auto tu = buf[u & mfh] * bus[u >> fh]; intermediates0[i] = tmp_g * tu * vu_val; break; }
				default: break;
			}
		}
		sync_current_stream();
	}
	cat_accum(TC_MAP, ct);
	
	ctimer_start(&ct);
	for(int i = 0; i < total_g; ++i)
	{
		int ty = C -> circuit[sumcheck_layer_id].gates[i].ty;
		int u = C -> circuit[sumcheck_layer_id].gates[i].u;
		int v = C -> circuit[sumcheck_layer_id].gates[i].v;
		switch(ty)
		{
			case 1: add_mult_sum[v].b = add_mult_sum[v].b + intermediates0[i]; break;
			case 0:
				add_mult_sum[v].b = add_mult_sum[v].b + intermediates0[i];
				addV_array[v].b = addV_array[v].b + intermediates1[i];
				break;
			case 5:
				for(int j = u; j < v; ++j)
				{
					auto tmp_u = beta_u_fhalf[j & mask_fhalf] * beta_u_shalf[j >> first_half];
					addV_array[0].b = addV_array[0].b + intermediates0[i] * tmp_u;
				}
				break;
			case 12:
			{
				auto tmp_g_vu = intermediates0[i];
				for(int j = u; j <= v; ++j)
				{
					auto tmp_u = beta_u_fhalf[j & mask_fhalf] * beta_u_shalf[j >> first_half];
					addV_array[0].b = addV_array[0].b + tmp_g_vu * tmp_u;
					tmp_g_vu = tmp_g_vu + tmp_g_vu;
				}
				break;
			}
			case 14:
			{
				auto tmp_g_vu = intermediates0[i];
				for(int j = 0; j < C -> circuit[sumcheck_layer_id].gates[i].parameter_length; ++j)
				{
					long long src = C -> circuit[sumcheck_layer_id].gates[i].src[j];
					auto tmp_u = beta_u_fhalf[src & mask_fhalf] * beta_u_shalf[src >> first_half];
					prime_field::field_element weight = C -> circuit[sumcheck_layer_id].gates[i].weight[j];
					addV_array[0].b = addV_array[0].b + tmp_g_vu * tmp_u * weight;
				}
				break;
			}
			case 6: addV_array[v].b = addV_array[v].b + intermediates0[i]; break;
			case 7:
				add_mult_sum[v].b = add_mult_sum[v].b - intermediates0[i];
				addV_array[v].b = addV_array[v].b + intermediates1[i];
				break;
			case 8:
				add_mult_sum[v].b = add_mult_sum[v].b + intermediates0[i];
				addV_array[v].b = addV_array[v].b + intermediates1[i];
				break;
			case 13:
				add_mult_sum[v].b = add_mult_sum[v].b - intermediates0[i];
				addV_array[v].b = addV_array[v].b + intermediates0[i];
				break;
			case 9: add_mult_sum[v].b = add_mult_sum[v].b + intermediates0[i]; break;
			case 10: addV_array[v].b = addV_array[v].b + intermediates0[i]; break;
			default: break;
		}
	}
	cat_accum(TC_MAP_REDUCE, ct);

	delete[] intermediates0;
	delete[] intermediates1;

	std::chrono::high_resolution_clock::time_point t1 = std::chrono::high_resolution_clock::now();
	std::chrono::duration<double> time_span = std::chrono::duration_cast<std::chrono::duration<double>>(t1 - t0);
	total_time += time_span.count();
}


quadratic_poly zk_prover::sumcheck_phase2_update(prime_field::field_element previous_random, int current_bit)
{
	std::chrono::high_resolution_clock::time_point t0 = std::chrono::high_resolution_clock::now();
	quadratic_poly ret = quadratic_poly(prime_field::field_element(0), prime_field::field_element(0), prime_field::field_element(0));
	int half = total_uv >> 1;

	ctimer_t ct; ctimer_start(&ct);
	FEReducer ra, rb, rc;
	{
		auto *vm = V_mult_add, *vmn = V_mult_add_new;
		auto *av = addV_array, *avn = addV_array_new;
		auto *ms = add_mult_sum, *msn = add_mult_sum_new;
		auto prev = previous_random;
		int bit = current_bit;
		cilk_gpu_for(size_t i = 0; i < (size_t)half; i++)
		{
			int g_zero = (int)(i << 1), g_one = (int)(i << 1 | 1);
			prime_field::field_element lva, lvb, laa, lab, lma, lmb;
			if(bit == 0)
			{
				lvb = vm[g_zero].b; lva = vm[g_one].b - lvb;
				lab = av[g_zero].b; laa = av[g_one].b - lab;
				lmb = ms[g_zero].b; lma = ms[g_one].b - lmb;
			}
			else
			{
				lvb = vm[g_zero].a * prev + vm[g_zero].b; lva = vm[g_one].a * prev + vm[g_one].b - lvb;
				lab = av[g_zero].a * prev + av[g_zero].b; laa = av[g_one].a * prev + av[g_one].b - lab;
				lmb = ms[g_zero].a * prev + ms[g_zero].b; lma = ms[g_one].a * prev + ms[g_one].b - lmb;
			}
			vmn[i].a = lva; vmn[i].b = lvb;
			avn[i].a = laa; avn[i].b = lab;
			msn[i].a = lma; msn[i].b = lmb;
			ra = ra + lma * lva;
			rb = rb + lma * lvb + lmb * lva + laa;
			rc = rc + lmb * lvb + lab;
		}
	}
	std::swap(V_mult_add, V_mult_add_new);
	std::swap(addV_array, addV_array_new);
	std::swap(add_mult_sum, add_mult_sum_new);
	ret.a = ra; ret.b = rb; ret.c = rc;
	total_uv >>= 1;
	cat_accum(TC_MAP_REDUCE, ct);

	std::chrono::high_resolution_clock::time_point t1 = std::chrono::high_resolution_clock::now();
	std::chrono::duration<double> time_span = std::chrono::duration_cast<std::chrono::duration<double>>(t1 - t0);
	total_time += time_span.count();
	return ret;
}


std::pair<prime_field::field_element, prime_field::field_element> zk_prover::sumcheck_finalize(prime_field::field_element previous_random)
{
	v_v = V_mult_add[0].eval(previous_random);
	return std::make_pair(v_u, v_v);
}
void zk_prover::proof_init()
{
}
