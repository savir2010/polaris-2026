#include <SoftwareSerial.h>
#include <Adafruit_MotorShield.h>

SoftwareSerial lidarSerial(12, 13);
Adafruit_MotorShield AFMS = Adafruit_MotorShield();
Adafruit_DCMotor *motor1 = AFMS.getMotor(1);
Adafruit_DCMotor *motor2 = AFMS.getMotor(2);
Adafruit_DCMotor *motor3 = AFMS.getMotor(3);
Adafruit_DCMotor *motor4 = AFMS.getMotor(4);

const int trigRight = 4;
const int echoRight = 5;

const int FRONT_STOP_DIST = 35; 
const int SIDE_MIN_SPACE  = 30; // Increased slightly for better clearance

unsigned long lastUpdate = 0;
const long interval = 200; 
int currentAngle = 0;      
String moveState = "STOP";
int lastValidDist = 0;

void setup() {
  Serial.begin(115200);
  lidarSerial.begin(115200);
  if (!AFMS.begin()) while (1);
  pinMode(trigRight, OUTPUT);
  pinMode(echoRight, INPUT);
}

void loop() {
  updateLidar(); 

  unsigned long currentMillis = millis();
  if (currentMillis - lastUpdate >= interval) {
    lastUpdate = currentMillis;

    float sideDist = readUltrasonic();
    
    // --- DECISION LOGIC ---
    if (lastValidDist > 0 && lastValidDist < FRONT_STOP_DIST) {
      moveState = "AVOIDING";
      stopAll();
      delay(100); // Let physical momentum stop

      // 1. Back up slightly to create "swing room" for the turn
      moveBackward(150, 300); 

      // 2. Decide direction based on side sensor
      if (sideDist > SIDE_MIN_SPACE) {
        moveState = "PIVOT_RIGHT";
        pivotRight(160, 490); 
        currentAngle += 90; 
      } 
      else {
        moveState = "PIVOT_LEFT";
        pivotLeft(160, 490);
        currentAngle -= 90;
      }
      
      // 3. Normalize angle to 0, 90, 180, 270
      if (currentAngle < 0) currentAngle += 360;
      currentAngle = currentAngle % 360;
      
      // 4. Clear buffers and pause to let sensors settle
      while(lidarSerial.available()) lidarSerial.read();
      lastValidDist = 999; // Reset dist so it doesn't loop immediately
    } 
    else {
      moveForward(150);
      moveState = "FORWARD";
    }

    // --- TELEMETRY ---
    Serial.print(currentMillis); Serial.print(",");
    Serial.print(lastValidDist);  Serial.print(",");
    Serial.print(sideDist);      Serial.print(",");
    Serial.print(currentAngle);   Serial.print(",");
    Serial.println(moveState);
  }
}

// --- MOVEMENT HELPERS ---

void moveForward(int speed) {
  motor1->setSpeed(speed); motor1->run(FORWARD);
  motor2->setSpeed(speed); motor2->run(FORWARD);
  motor3->setSpeed(speed); motor3->run(FORWARD);
  motor4->setSpeed(speed); motor4->run(FORWARD);
}

void moveBackward(int speed, int duration) {
  motor1->setSpeed(speed); motor1->run(BACKWARD);
  motor2->setSpeed(speed); motor2->run(BACKWARD);
  motor3->setSpeed(speed); motor3->run(BACKWARD);
  motor4->setSpeed(speed); motor4->run(BACKWARD);
  delay(duration);
  stopAll();
}

void pivotRight(int speed, int duration) {
  motor1->setSpeed(speed); motor1->run(FORWARD);  
  motor2->setSpeed(speed); motor2->run(FORWARD);
  motor3->setSpeed(speed); motor3->run(BACKWARD); 
  motor4->setSpeed(speed); motor4->run(BACKWARD);
  delay(duration);
  stopAll();
}

void pivotLeft(int speed, int duration) {
  motor1->setSpeed(speed); motor1->run(BACKWARD); 
  motor2->setSpeed(speed); motor2->run(BACKWARD);
    ->setSpeed(speed); motor3->run(FORWARD);  
  motor4>setSpeed(speed); motor4->run(FORWARD);
  delay(d-uration);
  stopAll();
}

void stopAll() {
  motor1->run(RELEASE); motor2->run(RELEASE);
  motor3->run(RELEASE); motor4->run(RELEASE);
}

// --- SENSOR HELPERS ---
void updateLidar() {
  while (lidarSerial.available() >= 9) {
    if (lidarSerial.read() == 0x59) {
      if (lidarSerial.peek() == 0x59) {
        lidarSerial.read(); 
        byte distL = lidarSerial.read();
        byte distH = lidarSerial.read();
        for (int i = 0; i < 5; i++) lidarSerial.read();
        int checkDist = distL + (distH << 8);
        if (checkDist > 0 && checkDist < 1200) lastValidDist = checkDist;
      }
    }
  }
}

float readUltrasonic() {
  digitalWrite(trigRight, LOW);
  delayMicroseconds(2);
  digitalWrite(trigRight, HIGH);
  delayMicroseconds(10);
  digitalWrite(trigRight, LOW);
  long duration = pulseIn(echoRight, HIGH, 20000); 
  if (duration == 0) return 999; 
  return duration * 0.034 / 2;
}