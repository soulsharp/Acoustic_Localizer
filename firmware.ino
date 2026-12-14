#include "driver/i2s_std.h"
#include <ESP32Servo.h>
#include <algorithm>

// Pins
#define SERVO_PIN 13

// Master
#define I2S0_BCLK GPIO_NUM_14 
#define I2S0_WS   GPIO_NUM_15
#define I2S0_DIN  GPIO_NUM_32   
#define I2S1_BCLK GPIO_NUM_26   
#define I2S1_WS   GPIO_NUM_27
#define I2S1_DIN  GPIO_NUM_33 

#define SAMPLE_RATE   44100
#define BLOCK_FRAMES  256
#define SERIAL_BAUD   1500000
#define WINDOW_BLOCKS 4         
#define POST_BLOCKS   1         

#define DET_HP_HZ         300.0f
#define DET_LP_HZ         3000.0f
#define TRIG_RATIO        6.0f    
#define ONSET_RATIO       3.0f    
#define MIN_RMS           150.0f  
#define MIN_CHANNELS      2      
#define NF_ALPHA          0.02f   
#define HOLDOFF_MS        650     
#define REJECT_HOLDOFF_MS 150     
#define REPLY_TIMEOUT_MS  400     

i2s_chan_handle_t rx0_handle = NULL;
i2s_chan_handle_t rx1_handle = NULL;
Servo pointerServo;

int32_t mic12Buffer[BLOCK_FRAMES * 2];
int32_t mic3Buffer[BLOCK_FRAMES * 2];
int16_t ringBuf[WINDOW_BLOCKS][BLOCK_FRAMES * 3];   
uint32_t blkIdx = 0;                               

struct __attribute__((packed)) Header {
    char     magic[4];     
    uint32_t seq;
    uint32_t sampleRate;
    uint16_t frames;
    uint16_t peak;
    uint32_t checksum;    
};
static uint8_t txBuf[sizeof(Header) + WINDOW_BLOCKS * BLOCK_FRAMES * 3 * sizeof(int16_t)] __attribute__((aligned(4)));
volatile size_t txLen = 0;
volatile bool txBusy = false;
TaskHandle_t txTaskHandle = NULL;
uint32_t seqNo = 0;


struct Biquad {
    float b0, b1, b2, a1, a2, z1 = 0, z2 = 0;
    inline float process(float x) {         
        float y = b0 * x + z1;
        z1 = b1 * x - a1 * y + z2;
        z2 = b2 * x - a2 * y;
        return y;
    }
};
Biquad hpf[3], lpf[3];

float nf[3] = {100, 100, 100};
float hist[4] = {0, 0, 0, 0};   
int histIdx = 0;

int pending = -1;                
bool awaitingReply = false;
uint32_t replyDeadline = 0, holdoffUntil = 0;

static inline bool before(uint32_t now, uint32_t t) { return (int32_t)(now - t) < 0; }

void makeBiquad(Biquad &q, bool highpass, float fc) {
    const float Q = 0.70710678f;
    float w0 = 2.0f * PI * fc / SAMPLE_RATE;
    float c = cosf(w0), al = sinf(w0) / (2.0f * Q);
    float a0 = 1.0f + al;
    if (highpass) { q.b0 = (1 + c) / 2; q.b1 = -(1 + c); q.b2 = (1 + c) / 2; }
    else          { q.b0 = (1 - c) / 2; q.b1 = 1 - c;    q.b2 = (1 - c) / 2; }
    q.b0 /= a0; q.b1 /= a0; q.b2 /= a0;
    q.a1 = (-2.0f * c) / a0;
    q.a2 = (1.0f - al) / a0;
    q.z1 = q.z2 = 0;
}

bool readI2SExact(i2s_chan_handle_t handle, uint8_t *buffer, size_t bytes) {
    size_t total = 0;
    while (total < bytes) {
        size_t got = 0;
        esp_err_t res = i2s_channel_read(handle, buffer + total, bytes - total, &got, portMAX_DELAY);
        if (res != ESP_OK || got == 0) return false;
        total += got;
    }
    return true;
}

bool setupI2S() {
    i2s_chan_config_t c0 = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_0, I2S_ROLE_MASTER);
    c0.dma_desc_num = 8;
    c0.dma_frame_num = BLOCK_FRAMES;
    if (i2s_new_channel(&c0, NULL, &rx0_handle) != ESP_OK) return false;
    i2s_std_config_t s0 = {
        .clk_cfg  = I2S_STD_CLK_DEFAULT_CONFIG(SAMPLE_RATE),
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_STEREO),
        .gpio_cfg = {
            .mclk = I2S_GPIO_UNUSED, .bclk = I2S0_BCLK, .ws = I2S0_WS,
            .dout = I2S_GPIO_UNUSED, .din = I2S0_DIN,
            .invert_flags = { .mclk_inv = false, .bclk_inv = false, .ws_inv = false },
        },
    };
    if (i2s_channel_init_std_mode(rx0_handle, &s0) != ESP_OK) return false;

    i2s_chan_config_t c1 = I2S_CHANNEL_DEFAULT_CONFIG(I2S_NUM_1, I2S_ROLE_SLAVE);
    c1.dma_desc_num = 8;
    c1.dma_frame_num = BLOCK_FRAMES;
    if (i2s_new_channel(&c1, NULL, &rx1_handle) != ESP_OK) return false;
    i2s_std_config_t s1 = {
        .clk_cfg  = I2S_STD_CLK_DEFAULT_CONFIG(SAMPLE_RATE),
        .slot_cfg = I2S_STD_PHILIPS_SLOT_DEFAULT_CONFIG(I2S_DATA_BIT_WIDTH_32BIT, I2S_SLOT_MODE_STEREO),
        .gpio_cfg = {
            .mclk = I2S_GPIO_UNUSED, .bclk = I2S1_BCLK, .ws = I2S1_WS,
            .dout = I2S_GPIO_UNUSED, .din = I2S1_DIN,
            .invert_flags = { .mclk_inv = false, .bclk_inv = false, .ws_inv = false },
        },
    };
    if (i2s_channel_init_std_mode(rx1_handle, &s1) != ESP_OK) return false;

    i2s_channel_enable(rx1_handle); 
    i2s_channel_enable(rx0_handle);
    return true;
}

bool readBlock(float e[3]) {
    const size_t bytes = BLOCK_FRAMES * 2 * sizeof(int32_t);
    if (!readI2SExact(rx0_handle, (uint8_t *)mic12Buffer, bytes)) return false;
    if (!readI2SExact(rx1_handle, (uint8_t *)mic3Buffer, bytes)) return false;

    int16_t *slot = ringBuf[blkIdx % WINDOW_BLOCKS];
    float acc[3] = {0, 0, 0};
    for (int i = 0; i < BLOCK_FRAMES; i++) {
        slot[3 * i]     = (int16_t)(mic12Buffer[2 * i] >> 16);   
        slot[3 * i + 1] = (int16_t)(mic12Buffer[2 * i + 1] >> 16);
        slot[3 * i + 2] = (int16_t)(mic3Buffer[2 * i] >> 16);      
        for (int ch = 0; ch < 3; ch++) {
            float y = lpf[ch].process(hpf[ch].process((float)slot[3 * i + ch]));
            acc[ch] += y * y;
        }
    }
    blkIdx++;
    for (int ch = 0; ch < 3; ch++) e[ch] = sqrtf(acc[ch] / BLOCK_FRAMES);
    return true;
}

static inline float histMean() { return (hist[0] + hist[1] + hist[2] + hist[3]) * 0.25f; }
static inline void pushHist(float v) { hist[histIdx] = v; histIdx = (histIdx + 1) & 3; }
static inline float meanOf(const float e[3]) { return (e[0] + e[1] + e[2]) / 3.0f; }

bool detect(const float e[3]) {
    int above = 0;
    for (int ch = 0; ch < 3; ch++)
        if (e[ch] > fmaxf(TRIG_RATIO * nf[ch], MIN_RMS)) above++;
    float onset = meanOf(e) / fmaxf(histMean(), 1.0f);
    bool trig = (above >= MIN_CHANNELS) && (onset > ONSET_RATIO);
    pushHist(meanOf(e));                     
    if (!trig) {
        for (int ch = 0; ch < 3; ch++) {
            float a = (e[ch] < 2.0f * nf[ch]) ? NF_ALPHA : NF_ALPHA / 10.0f;  
            nf[ch] = (1.0f - a) * nf[ch] + a * e[ch];
        }
    }
    return trig;
}

static uint32_t adler32(const uint8_t *d, size_t n) {  
    uint32_t a = 1, b = 0;
    for (size_t i = 0; i < n; i++) { a = (a + d[i]) % 65521; b = (b + a) % 65521; }
    return (b << 16) | a;
}

void txTask(void *) {
    for (;;) {
        ulTaskNotifyTake(pdTRUE, portMAX_DELAY);
        Serial.write(txBuf, txLen);          
        txBusy = false;
    }
}

void sendSnapshot() {
    Header *h = (Header *)txBuf;
    memcpy(h->magic, "SNAP", 4);
    h->seq = seqNo++;
    h->sampleRate = SAMPLE_RATE;
    h->frames = WINDOW_BLOCKS * BLOCK_FRAMES;

    int16_t *dst = (int16_t *)(txBuf + sizeof(Header));
    for (int s = 0; s < WINDOW_BLOCKS; s++)
        memcpy(dst + s * BLOCK_FRAMES * 3, ringBuf[(blkIdx + s) % WINDOW_BLOCKS], BLOCK_FRAMES * 3 * sizeof(int16_t));

    int peak = 0;
    for (int i = 0; i < WINDOW_BLOCKS * BLOCK_FRAMES * 3; i++) {
        int v = abs((int)dst[i]);
        if (v > peak) peak = v;
    }
    h->peak = (uint16_t)min(peak, 65535);
    h->checksum = adler32((const uint8_t *)dst, WINDOW_BLOCKS * BLOCK_FRAMES * 3 * sizeof(int16_t));

    txLen = sizeof(Header) + WINDOW_BLOCKS * BLOCK_FRAMES * 3 * sizeof(int16_t);
    txBusy = true;
    awaitingReply = true;
    replyDeadline = millis() + REPLY_TIMEOUT_MS;
    xTaskNotifyGive(txTaskHandle);
}

void setup() {
    Serial.begin(SERIAL_BAUD);
    pointerServo.attach(SERVO_PIN, 500, 2400);
    pointerServo.write(90);
    delay(1500);

    for (int ch = 0; ch < 3; ch++) {
        makeBiquad(hpf[ch], true, DET_HP_HZ);
        makeBiquad(lpf[ch], false, DET_LP_HZ);
    }
    if (!setupI2S()) {
        while (true) { Serial.println("I2S setup failed"); delay(1000); }
    }

    float e[3];
    for (int i = 0; i < 40; i++) readBlock(e);         

    const int NF_BLOCKS = SAMPLE_RATE / BLOCK_FRAMES;  
    static float eAll[SAMPLE_RATE / BLOCK_FRAMES][3];
    static float tmp[SAMPLE_RATE / BLOCK_FRAMES];
    for (int i = 0; i < NF_BLOCKS; i++) {
        readBlock(e);
        for (int ch = 0; ch < 3; ch++) eAll[i][ch] = e[ch];
    }
    for (int ch = 0; ch < 3; ch++) {              
        for (int i = 0; i < NF_BLOCKS; i++) tmp[i] = eAll[i][ch];
        std::nth_element(tmp, tmp + NF_BLOCKS / 2, tmp + NF_BLOCKS);
        nf[ch] = fmaxf(tmp[NF_BLOCKS / 2], 1.0f);
    }
    for (int i = 0; i < 4; i++) pushHist(meanOf(nf));

    xTaskCreatePinnedToCore(txTask, "tx", 4096, NULL, 1, &txTaskHandle, 0);
    Serial.write((const uint8_t *)"RDY!", 4);
}

void loop() {
    while (Serial.available() > 0) {
        int b = Serial.read();
        if (b >= 0 && b <= 180) {
            pointerServo.write(b);
            holdoffUntil = millis() + HOLDOFF_MS;
            awaitingReply = false;
        } else if (b == 255) {
            holdoffUntil = millis() + REJECT_HOLDOFF_MS;
            awaitingReply = false;
        }
    }
    if (awaitingReply && !before(millis(), replyDeadline)) {
        awaitingReply = false;
        holdoffUntil = millis() + REJECT_HOLDOFF_MS;
    }

    // 2. next audio block
    float e[3];
    if (!readBlock(e)) return;

    if (awaitingReply || txBusy || before(millis(), holdoffUntil)) {
        pushHist(meanOf(e));       
        return;
    }
    if (pending < 0) {
        if (detect(e)) pending = POST_BLOCKS;
    } else {
        pending--;
        pushHist(meanOf(e));
    }
    if (pending == 0) {
        pending = -1;
        sendSnapshot();
    }
}