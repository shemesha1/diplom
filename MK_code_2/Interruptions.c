#include "Interruptions.h"
#include "main.h"

volatile uint8_t Counter_UART = 0;
volatile uint8_t error, data;

volatile uint16_t timeout_UART_cnt = 0;
volatile uint16_t timeout_sensor_cnt = 0;

volatile uint8_t varBuf_Rxd[RECEIVE_BYTE_UART] = {0};
volatile uint8_t varBuf_Txd[TRANSMIT_BYTE_UART] = {0};

volatile uint8_t rx_frame_ready = 0;
volatile uint8_t rx_active_flg = 0;
volatile uint8_t stat_trans = 0;
volatile uint8_t TX_complete_flg = 0;

volatile uint8_t sensor_rx_buf[20];
volatile uint8_t sensor_rx_cnt = 0;
volatile uint8_t sensor_frame_ready = 0;
volatile uint8_t TX0_complete_flg = 1;
volatile uint8_t sensor_tx_buf[20];
volatile uint8_t sensor_tx_len = 0;
volatile uint8_t sensor_tx_cnt = 0;

ISR(USART1_RX_vect)
{
	uint8_t ninth_bit;
	error = UCSR1A;
	ninth_bit = (UCSR1B & (1<<RXB81)) ? 1 : 0;
	data = UDR1;

	if (error & ((1<<FE1)|(1<<DOR1)|(1<<UPE1)))
	{
		Counter_UART = 0;
		rx_active_flg = 0;
		timeout_UART_cnt = 0;
		return;
	}

	if (UCSR1A & (1<<MPCM1))
	{
		if (ninth_bit && data == MODULE_ADDR)
		{
			UCSR1A &= ~(1<<MPCM1);
			Counter_UART = 0;
			rx_active_flg = 1;
			timeout_UART_cnt = 1;
		}
		return;
	}

	if (Counter_UART == 0)
	timeout_UART_cnt = 1;

	if (Counter_UART < RECEIVE_BYTE_UART)
	varBuf_Rxd[Counter_UART++] = data;

	if (Counter_UART >= RECEIVE_BYTE_UART)
	{
		Counter_UART = 0;
		rx_active_flg = 0;
		timeout_UART_cnt = 0;

		if (CheckSumUART() < 0)
		{
			UCSR1A |= (1<<MPCM1);
			return;
		}

		rx_frame_ready = 1;
		UCSR1A |= (1<<MPCM1);
	}
}

ISR(USART1_UDRE_vect)
{
	{
		if (Counter_UART < TRANSMIT_BYTE_UART && stat_trans)
		{
			UDR1 = varBuf_Txd[Counter_UART++];
		}
		else
		{
			UCSR1B &= ~(1<<UDRIE1);
			TX_complete_flg = 1;
			Counter_UART = 0;
		}
	}

}

ISR(USART1_TX_vect)
{
	stat_trans = 0;
	UCSR1B = (1<<RXEN1)|(1<<RXCIE1);
	UCSR1A |= (1<<MPCM1);
	PORTD &= ~(1<<PD4);
}

ISR(USART0_RX_vect)
{
	uint8_t b = UDR0;

	if (sensor_rx_cnt < sizeof(sensor_rx_buf))
	sensor_rx_buf[sensor_rx_cnt++] = b;

	timeout_sensor_cnt = 1;

	if (sensor_rx_cnt >= 14)
	sensor_frame_ready = 1;
}

ISR(USART0_UDRE_vect)
{
	if (sensor_tx_cnt < sensor_tx_len)
	{
		UDR0 = sensor_tx_buf[sensor_tx_cnt++];
	}
	else
	{
		UCSR0B &= ~(1<<UDRIE0);
	}
}

ISR(USART0_TX_vect)
{
	TX0_complete_flg = 1;
	sensor_tx_cnt = 0;
}

ISR(TIMER0_COMPA_vect)
{
	if (timeout_UART_cnt)
	timeout_UART_cnt++;

	if (timeout_UART_cnt > UART_TIMEOUT_TICKS)
	{
		Counter_UART = 0;
		rx_active_flg = 0;
		UCSR1A |= (1<<MPCM1);
		timeout_UART_cnt = 0;
	}

	if (timeout_sensor_cnt)
	timeout_sensor_cnt++;
}

int CheckSumUART(void)
{
	uint8_t sum = varBuf_Rxd[0] + varBuf_Rxd[1] + varBuf_Rxd[2];
	sum = ~sum;
	return (sum == varBuf_Rxd[3]) ? 0 : -1;
}
