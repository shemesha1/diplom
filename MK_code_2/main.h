#ifndef MAIN_H_
#define MAIN_H_

#include <avr/io.h>
#include <math.h>
#include <stdint.h>

#include "mcu_init.h"
#include "Interruptions.h"

#define MODULE_ADDR    0x02
#define CMD_REQ_ACCEL  0x13

typedef struct
{
	float ax;
	float ay;
	float az;
	float roll_deg;
	float pitch_deg;
} sensor_data_t;

extern volatile sensor_data_t g_sensor_data;
extern volatile uint8_t error_flg;
extern volatile uint8_t new_data_flg;

void Exch_sensor(void);
void Exch_master(void);

#endif
