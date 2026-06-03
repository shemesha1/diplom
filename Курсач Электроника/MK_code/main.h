#ifndef MAIN_H_
#define MAIN_H_

#include <avr/io.h>
#include <avr/interrupt.h>
#include <math.h>

#include "mcu_init.h"
#include "Interruptions.h"
#include "dmc5000.h"
#include "rs485.h"

#define MODULE_ADDR     0x02
#define CMD_REQ_ACCEL   0x13

#endif