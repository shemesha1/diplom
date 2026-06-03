#include "Interruptions.h"

volatile uint8_t rs485_rx_buf[4];
volatile uint8_t rs485_pos = 0;

extern volatile uint8_t
nt8_t rs485_cmd;
extern volatile uint8_t rs485_addr;
extern volatile uint8_t rs485_flag;

// -------------------------------
// UART1 RX — приём команд ведущего
// -------------------------------
ISR(USART1_RX_vect)
{
    uint8_t b = UDR1;

    switch (rs485_pos)
    {
        case 0:
            if (b == 0x55) { rs485_pos = 1; }
            break;

        case 1:
            rs485_rx_buf[1] = b; rs485_pos = 2; break;

        case 2:
            rs485_addr = b; rs485_pos = 3; break;

        case 3:
            rs485_cmd = b;
            rs485_flag = 1;
            rs485_pos = 0;
            break;

        default:
            rs485_pos = 0;
            break;
    }
}

// -------------------------------
// UART1 UDRE — передача по 485
// -------------------------------
volatile const uint8_t *tx_ptr;
volatile uint8_t tx_len;
volatile uint8_t tx_pos = 0;

ISR(USART1_UDRE_vect)
{
    if (tx_pos < tx_len)
    {
        UDR1 = tx_ptr[tx_pos++];
    }
    else
    {
        UCSR1B &= ~(1<<UDRIE1); 
        PORTD &= ~(1<<PD4);
        tx_pos = 0;
    }
}
