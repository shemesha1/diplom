#include "main.h"

volatile sensor_data_t g_sensor_data = {0};
volatile uint8_t error_flg = 0;
volatile uint8_t new_data_flg = 0;
volatile uint8_t Rx_from_M = 0;
static uint16_t uart_timeout_cnt = 0;
static uint16_t sensor_timeout_cnt = 0;

static float BytesToFloat(const uint8_t *b)
{
    float f;
    uint8_t *p = (uint8_t*)&f;

    p[0] = b[0];
    p[1] = b[1];
    p[2] = b[2];
    p[3] = b[3];

    return f;
}


static uint8_t CheckSumSensor(const uint8_t *buf, uint8_t len)
{
	uint8_t sum = 0;

	for (uint8_t i = 0; i < (len + 1); i++)
	{
		sum += buf[i];
	}

	sum = ~sum;
	return sum;
}

void Exch_sensor(void)
{
	static uint8_t state = 0;
	static uint8_t tx_index = 0;

	static const uint8_t req[5] = {0x77,0x04,0x00,0x5A,0x5E};

	switch (state)
	{
		case 0:
		{
			if (tx_index < 5)
			{
				if (UCSR0A & (1<<UDRE0))
				UDR0 = req[tx_index++];
			}
			else
			{
				if (TX0_complete_flg)
				{
					TX0_complete_flg = 0;
					sensor_rx_cnt = 0;
					sensor_frame_ready = 0;
					timeout_sensor_cnt = 1;
					state = 1;
				}
			}
			break;
		}

		case 1:
		{
			if (sensor_frame_ready)
			{
				state = 2;
			}
			else if (timeout_sensor_cnt < SENSOR_TIMEOUT_TICKS)
			{
				sensor_timeout_cnt++;
			}
			else
			{
				error_flg |= 0x01;
				tx_index = 0;
				timeout_sensor_cnt = 0;
				state = 0;
			}
			break;
		}

		case 2:
		{
		    if (sensor_rx_buf[0] != 0x77)
		    {
			    error_flg |= 0x04;
			    tx_index = 0;
			    state = 0;
			    break;
		    }

		    uint8_t len = sensor_rx_buf[1];

		    if (sensor_rx_cnt < (len + 2))
		    {
			    error_flg |= 0x08;
			    tx_index = 0;
			    state = 0;
			    break;
		    }

		    uint8_t crc = CheckSumSensor(sensor_rx_buf, len);
		    if (crc != sensor_rx_buf[len + 1])
		    {
			    error_flg |= 0x10;
			    tx_index = 0;
			    state = 0;
			    break;
		    }


		    float ax = BytesToFloat(&sensor_rx_buf[2]);
		    float ay = BytesToFloat(&sensor_rx_buf[6]);
		    float az = BytesToFloat(&sensor_rx_buf[10]);

		    float roll  = atan2f(ay, az) * 57.29578f;
		    float pitch = atan2f(-ax, sqrtf(ay*ay + az*az)) * 57.29578f;

		    g_sensor_data.ax = ax;
		    g_sensor_data.ay = ay;
		    g_sensor_data.az = az;
		    g_sensor_data.roll_deg  = roll;
		    g_sensor_data.pitch_deg = pitch;

		    new_data_flg = 1;

		    tx_index = 0;
		    state = 0;
		    break;
	    }
	}
}

void Exch_master(void)
{
    static uint8_t state = 0;

    switch (state)
    {
        case 0:
        {
            if (rx_active_flg)
            {
				uart_timeout_cnt = 0;
                state = 1;
            }
            break;
        }

        case 1:
        {
            if (rx_frame_ready)
            {
                state = 2;
            }
            else if (timeout_UART_cnt < UART_TIMEOUT_TICKS)
            {
				uart_timeout_cnt++;
            }
			else
			{
				timeout_UART_cnt = 0;
				rx_active_flg = 0;
				state = 0;
			}
            break;
        }

        case 2:
        {
            rx_frame_ready = 0;

            if (varBuf_Rxd[0] == 0x55 &&
                varBuf_Rxd[2] == MODULE_ADDR &&
                varBuf_Rxd[3] == CMD_REQ_ACCEL)
            {
                Rx_from_M = varBuf_Rxd[3];

                if (new_data_flg)
                {
                    uint8_t status = (error_flg == 0) ? 1 : 0;

                    int16_t roll_cent  = (int16_t)(g_sensor_data.roll_deg  * 100.0f);
                    int16_t pitch_cent = (int16_t)(g_sensor_data.pitch_deg * 100.0f);

                    uint8_t i = 0;
                    varBuf_Txd[i++] = 0x55; 
                    varBuf_Txd[i++] = 0x08; 
                    varBuf_Txd[i++] = MODULE_ADDR;
                    varBuf_Txd[i++] = (CMD_REQ_ACCEL | 0x80);
                    varBuf_Txd[i++] = status;

                    varBuf_Txd[i++] = (uint8_t)(roll_cent >> 8);
                    varBuf_Txd[i++] = (uint8_t)(roll_cent & 0xFF);
                    varBuf_Txd[i++] = (uint8_t)(pitch_cent >> 8);
                    varBuf_Txd[i++] = (uint8_t)(pitch_cent & 0xFF);

                    uint8_t chk = 0;
                    for (uint8_t j=0; j<i; j++) chk += varBuf_Txd[j];
                    varBuf_Txd[i] = chk;

                    PORTD |= (1 << PD4);         
                    stat_trans = 1;
                    TX_complete_flg = 0;

                    UCSR1A &= ~(1 << MPCM1);      
                    UCSR1B |= (1 << UDRIE1);    

                    while (!TX_complete_flg)
                    {

                    }

                    UCSR1B &= ~(1 << UDRIE1);
                    UCSR1B |= (1 << RXEN1) | (1 << RXCIE1);
                    UCSR1A |= (1 << MPCM1);
                    PORTD &= ~(1 << PD4);

                    new_data_flg = 0;
                }
                else
                {
                }
            }

            state = 0;
            break;
        }

        default:
        {
            state = 0;
            break;
        }
    }
}


int main(void)
{
    MCU_Init();
    sei();

    while (1)
    {
        Exch_sensor();
        Exch_master();
    }
}
