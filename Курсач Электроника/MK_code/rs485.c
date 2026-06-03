#include "rs485.h"
#include "Interruptions.h"

void RS485_Send(const uint8_t *data, uint8_t len)
{
    // включение DE
    PORTD |= (1<<PD4);

    tx_ptr = data;
    tx_len = len;
    tx_pos = 0;

    UCSR1B |= (1<<UDRIE1);
}

void RS485_SendAngles(uint8_t status, int16_t roll_cent, int16_t pitch_cent)
{
    uint8_t buf[10];
    uint8_t i = 0;

    buf[i++] = 0x55;
    buf[i++] = 0x08;
    buf[i++] = MODULE_ADDR;
    buf[i++] = (CMD_REQ_ACCEL | 0x80);
    buf[i++] = status;

    buf[i++] = (roll_cent >> 8) & 0xFF;
    buf[i++] = (roll_cent & 0xFF);

    buf[i++] = (pitch_cent >> 8) & 0xFF;
    buf[i++] = (pitch_cent & 0xFF);

    uint8_t chk = 0;
    for (uint8_t j=0;j<i;j++) chk += buf[j];
    buf[i++] = chk;

    RS485_Send(buf, i);
}