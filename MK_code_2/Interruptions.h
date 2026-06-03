#ifndef INTERRUPIONS_H_
#define INTERRUPIONS_H_

#include <avr/io.h>
#include <avr/interrupt.h>
#include <stdint.h>

#define RECEIVE_BYTE_UART     4
#define TRANSMIT_BYTE_UART    10

#define UART_TIMEOUT_TICKS    10
#define SENSOR_TIMEOUT_TICKS  50

extern volatile uint8_t varBuf_Rxd[];
extern volatile uint8_t varBuf_Txd[];
extern volatile uint8_t rx_frame_ready;
extern volatile uint8_t rx_active_flg;
extern volatile uint8_t stat_trans;
extern volatile uint8_t TX_complete_flg;
extern volatile uint16_t timeout_UART_cnt;

extern volatile uint8_t sensor_rx_buf[];
extern volatile uint8_t sensor_rx_cnt;
extern volatile uint8_t sensor_frame_ready;
extern volatile uint8_t TX0_complete_flg;
extern volatile uint16_t timeout_sensor_cnt;

int CheckSumUART(void);

#endif
