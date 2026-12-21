// inc/config.h

#ifndef CONFIG_H
#define CONFIG_H

/*
 * Length of each delay unit: k gives a delay of 2^k samples.
 * Needs exactly NU_DELAY entries.
 */
#define DELAY_K				0,0,\
							1,1,\
							2,2,\
							3,3,\
							4,4,\
							5,5,\
							6,6,\
							7,7,\
							8,8,\
							9,9,\
							10,10,\
							11,11,\
							12,12,\
							13,13,\
							14,14,\
							15,15,\
							16,16,\
							17,17,\
							18,18,\
							19,19

/*
 * Number of units of each type.
 *   NU_DELAY  delay units, remember past samples (filters, echoes)
 *   NU_TANH   tanh units, saturate their input (distortion)
 *   NU_MUL    multiply units, product of two inputs (gain, modulation)
 *   NU_CONST  constant units, always output 1 (bias); one is enough
 */
#define NU_DELAY			40
#define NU_TANH				20
#define NU_MUL				20
#define NU_CONST			1

/*
 * Soft limit on delay and multiply unit inputs: U_LIM * tanh(x / U_LIM).
 * Keeps feedback loops from blowing up. Write it as 4.0, not 4: an
 * integer breaks the Faust export.
 */
#define U_LIM				4.0

/* Sample rate in Hz. */
#define SAMPLE_RATE			48000

/*
 * Fraction of each recording held out for validation.
 */
#define VALID_R				0.10

/*
 * Number of dry recordings (dry0.wav ... dry<NSEG-1>.wav). Each training
 * step uses one chunk of every recording, so this is also the batch size.
 */
#define NSEG				16

/* Chunk length in samples. The weights are updated once per chunk. */
#define CHUNK_LEN			4096

/*
 * How many samples back the gradients flow, counted from the end of the
 * chunk. Use at least CHUNK_LEN. Higher values can learn longer echoes
 * and tails, but make training slower.
 */
#define BPTT_LEN			24000

/*
 * Latency of the trained model in samples. Each unit adds at least one
 * sample of delay, so higher values allow longer chains of units.
 */
#define LATENCY				6

/*
 * Number of training threads. Each works on one recording at a time, so
 * more than NSEG does not help.
 */
#define NTHREAD				16

/* Gradients with a larger L2 norm than this are scaled down to it. */
#define CLIP_NORM			1.0

/*
 * Training presets.
 *   PRESET_SMOKE     tiny run
 *   PRESET_QUICK     short run
 *   PRESET_NORMAL    the default
 *   PRESET_THOROUGH  long run
 */
#define PRESET_SMOKE		0
#define PRESET_QUICK		1
#define PRESET_NORMAL		2
#define PRESET_THOROUGH		3

/* The preset to train with. */
#define TRAIN_PRESET		PRESET_QUICK

/*
 *   EPOCHS           maximum number of passes over the training data
 *   LR_INIT          initial learning rate (Adam)
 *   LR_DECAY         the learning rate is multiplied by this when training
 *                    stalls or diverges
 *   LR_MIN           training stops once the learning rate drops below this
 *   PATIENCE         epochs in a row without improvement before the
 *                    learning rate is decayed
 *   MIN_REL_IMPROVE  relative drop in validation error that counts as an
 *                    improvement
 *   MAX_RECOVER      how many times a diverged run goes back to its best
 *                    weights before giving up
 */
#if TRAIN_PRESET == PRESET_SMOKE
	#define EPOCHS				2
	#define LR_INIT				(6e-4)
	#define LR_DECAY			0.5
	#define LR_MIN				(1e-4)
	#define PATIENCE			1
	#define MIN_REL_IMPROVE		(1e-3)
	#define MAX_RECOVER			0
#elif TRAIN_PRESET == PRESET_QUICK
	#define EPOCHS				12
	#define LR_INIT				(1e-3)
	#define LR_DECAY			0.5
	#define LR_MIN				(5e-5)
	#define PATIENCE			2
	#define MIN_REL_IMPROVE		(2e-3)
	#define MAX_RECOVER			2
#elif TRAIN_PRESET == PRESET_NORMAL
	#define EPOCHS				40
	#define LR_INIT				(6e-4)
	#define LR_DECAY			0.5
	#define LR_MIN				(1e-5)
	#define PATIENCE			5
	#define MIN_REL_IMPROVE		(1e-3)
	#define MAX_RECOVER			3
#elif TRAIN_PRESET == PRESET_THOROUGH
	#define EPOCHS				120
	#define LR_INIT				(6e-4)
	#define LR_DECAY			0.5
	#define LR_MIN				(3e-6)
	#define PATIENCE			10
	#define MIN_REL_IMPROVE		(5e-4)
	#define MAX_RECOVER			5
#else
	#error "unknown TRAIN_PRESET"
#endif

#endif
