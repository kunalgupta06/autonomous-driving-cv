import sys
import os

# Add CARLA paths for agents module
CARLA_ROOT = r"C:\Users\Kshitij\Downloads\CARLA_0.9.8\WindowsNoEditor"
sys.path.append(os.path.join(CARLA_ROOT, "PythonAPI", "carla"))
sys.path.append(os.path.join(CARLA_ROOT, "PythonAPI"))

import carla
import random
import time
import cv2
import numpy as np
from collections import deque
from enum import Enum

from agents.navigation.basic_agent import BasicAgent


class DrivingState(Enum):
    """States for rule-based decision framework"""
    NORMAL = "NORMAL"
    OBSTACLE_DETECTED = "OBSTACLE_DETECTED"
    LANE_DEVIATION = "LANE_DEVIATION"
    RED_LIGHT = "RED_LIGHT"
    YELLOW_LIGHT = "YELLOW_LIGHT"
    APPROACHING_TURN = "APPROACHING_TURN"


class PIDController:
    """
    PID controller for smooth steering corrections
    Eliminates zigzag behavior
    """
    def __init__(self, kp=0.5, ki=0.0, kd=0.3):
        self.kp = kp  # Proportional gain
        self.ki = ki  # Integral gain
        self.kd = kd  # Derivative gain
        
        self.error_integral = 0.0
        self.previous_error = 0.0
        self.max_integral = 10.0
        
    def update(self, error, dt=0.05):
        """Calculate PID control output"""
        # Proportional term
        p_term = self.kp * error
        
        # Integral term (with anti-windup)
        self.error_integral += error * dt
        self.error_integral = np.clip(self.error_integral, -self.max_integral, self.max_integral)
        i_term = self.ki * self.error_integral
        
        # Derivative term
        error_derivative = (error - self.previous_error) / dt if dt > 0 else 0.0
        d_term = self.kd * error_derivative
        
        # Update state
        self.previous_error = error
        
        # Total control output
        output = p_term + i_term + d_term
        return np.clip(output, -1.0, 1.0)
    
    def reset(self):
        """Reset controller state"""
        self.error_integral = 0.0
        self.previous_error = 0.0


class SmoothingFilter:
    """Exponential moving average filter for control smoothing"""
    def __init__(self, alpha=0.3):
        self.alpha = alpha  # Smoothing factor (lower = smoother)
        self.value = 0.0
        
    def update(self, new_value):
        """Apply exponential smoothing"""
        self.value = self.alpha * new_value + (1 - self.alpha) * self.value
        return self.value
    
    def reset(self):
        self.value = 0.0


class LaneDetector:
    """Enhanced lane detection with stability improvements"""
    
    def __init__(self):
        self.lane_detected = False
        self.left_line = None
        self.right_line = None
        self.lane_centerline = None
        self.lane_deviation = 0.0
        self.detection_confidence = 0.0
        
        # Temporal smoothing for stability
        self.deviation_history = deque(maxlen=10)
        self.smoothed_deviation = 0.0
        
    def preprocess_with_edges(self, image):
        """Advanced preprocessing pipeline"""
        # Convert to grayscale
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        
        # Adaptive histogram equalization for better contrast
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(gray)
        
        # Gaussian blur
        blur = cv2.GaussianBlur(enhanced, (5, 5), 0)
        
        # Canny edge detection with optimal thresholds
        edges = cv2.Canny(blur, 50, 150)
        
        return gray, blur, edges
    
    def apply_roi_mask(self, edges):
        """Improved ROI with dynamic adjustment"""
        height, width = edges.shape
        mask = np.zeros_like(edges)
        
        # Wider trapezoidal ROI for better lane capture
        polygon = np.array([[
            (int(width * 0.05), height),
            (int(width * 0.95), height),
            (int(width * 0.55), int(height * 0.55)),
            (int(width * 0.45), int(height * 0.55))
        ]], np.int32)
        
        cv2.fillPoly(mask, polygon, 255)
        masked_edges = cv2.bitwise_and(edges, mask)
        
        return masked_edges
    
    def detect_lanes(self, image):
        """Main lane detection with enhanced stability"""
        gray, blur, edges = self.preprocess_with_edges(image)
        masked_edges = self.apply_roi_mask(edges)
        
        # Hough Transform with tuned parameters
        lines = cv2.HoughLinesP(
            masked_edges,
            rho=1,                  # Higher resolution
            theta=np.pi/180,
            threshold=40,           # Lower threshold for more detections
            minLineLength=30,
            maxLineGap=150          # Allow larger gaps
        )
        
        height, width = image.shape[:2]
        
        if lines is not None and len(lines) > 0:
            self.lane_detected = True
            self._separate_and_average_lanes(lines, width, height)
            self._calculate_centerline(width, height)
            self._calculate_deviation_smoothed(width)
            self.detection_confidence = min(len(lines) / 15.0, 1.0)
            return self._draw_enhanced_lanes(image, width, height)
        else:
            self.lane_detected = False
            self.detection_confidence = 0.0
            # Use last known deviation if recent
            if len(self.deviation_history) > 0:
                self.smoothed_deviation = sum(self.deviation_history) / len(self.deviation_history)
            return image
    
    def _separate_and_average_lanes(self, lines, width, height):
        """Improved lane separation with outlier rejection"""
        left_lines = []
        right_lines = []
        
        for line in lines:
            x1, y1, x2, y2 = line[0]
            if x2 - x1 == 0:
                continue
            
            slope = (y2 - y1) / (x2 - x1)
            
            # Stricter slope filtering
            if -0.9 < slope < -0.4 and x1 < width * 0.55:  # Left lane
                left_lines.append(line)
            elif 0.4 < slope < 0.9 and x1 > width * 0.45:  # Right lane
                right_lines.append(line)
        
        self.left_line = self._extrapolate_line(left_lines, height) if len(left_lines) > 0 else None
        self.right_line = self._extrapolate_line(right_lines, height) if len(right_lines) > 0 else None
    
    def _extrapolate_line(self, lines, height):
        """RANSAC-based line fitting for robustness"""
        if not lines or len(lines) < 2:
            return None
        
        # Collect points
        points = []
        for line in lines:
            x1, y1, x2, y2 = line[0]
            points.extend([(x1, y1), (x2, y2)])
        
        if len(points) < 4:
            return None
        
        # Convert to numpy arrays
        xs = np.array([p[0] for p in points])
        ys = np.array([p[1] for p in points])
        
        # Polynomial fit (1st degree = line)
        try:
            poly = np.polyfit(ys, xs, 1)
        except:
            return None
        
        # Extrapolate to image boundaries
        y_bottom = height
        y_top = int(height * 0.55)
        
        x_bottom = int(np.polyval(poly, y_bottom))
        x_top = int(np.polyval(poly, y_top))
        
        return [[x_bottom, y_bottom, x_top, y_top]]
    
    def _calculate_centerline(self, width, height):
        """Calculate lane center with fallback strategies"""
        if self.left_line is not None and self.right_line is not None:
            # Both lanes detected - ideal case
            x1_l, y1_l, x2_l, y2_l = self.left_line[0]
            x1_r, y1_r, x2_r, y2_r = self.right_line[0]
            
            x_center_bottom = (x1_l + x1_r) // 2
            x_center_top = (x2_l + x2_r) // 2
            
            self.lane_centerline = [[x_center_bottom, height, x_center_top, int(height * 0.55)]]
            
        elif self.left_line is not None:
            # Only left lane - estimate right
            x1_l, y1_l, x2_l, y2_l = self.left_line[0]
            lane_width = int(width * 0.4)  # Assume standard lane width
            
            x_center_bottom = x1_l + lane_width // 2
            x_center_top = x2_l + lane_width // 2
            
            self.lane_centerline = [[x_center_bottom, height, x_center_top, int(height * 0.55)]]
            
        elif self.right_line is not None:
            # Only right lane - estimate left
            x1_r, y1_r, x2_r, y2_r = self.right_line[0]
            lane_width = int(width * 0.4)
            
            x_center_bottom = x1_r - lane_width // 2
            x_center_top = x2_r - lane_width // 2
            
            self.lane_centerline = [[x_center_bottom, height, x_center_top, int(height * 0.55)]]
        else:
            self.lane_centerline = None
    
    def _calculate_deviation_smoothed(self, width):
        """Calculate deviation with temporal smoothing"""
        if self.lane_centerline is not None:
            x_center, _, _, _ = self.lane_centerline[0]
            image_center = width // 2
            deviation = x_center - image_center
            
            # Add to history
            self.deviation_history.append(deviation)
            
            # Exponential moving average
            weights = np.exp(np.linspace(-1, 0, len(self.deviation_history)))
            weights /= weights.sum()
            
            self.smoothed_deviation = np.average(list(self.deviation_history), weights=weights)
            self.lane_deviation = self.smoothed_deviation
        else:
            # Gradually decay deviation if no detection
            if len(self.deviation_history) > 0:
                self.lane_deviation = self.smoothed_deviation * 0.9
    
    def _draw_enhanced_lanes(self, image, width, height):
        """Enhanced visualization with better overlays"""
        overlay = image.copy()
        
        # Draw detected lines
        if self.left_line is not None:
            x1, y1, x2, y2 = self.left_line[0]
            cv2.line(overlay, (x1, y1), (x2, y2), (0, 255, 0), 8)
            
        if self.right_line is not None:
            x1, y1, x2, y2 = self.right_line[0]
            cv2.line(overlay, (x1, y1), (x2, y2), (0, 255, 0), 8)
        
        # Fill lane area with transparency
        if self.left_line is not None and self.right_line is not None:
            x1_l, y1_l, x2_l, y2_l = self.left_line[0]
            x1_r, y1_r, x2_r, y2_r = self.right_line[0]
            
            pts = np.array([[x1_l, y1_l], [x2_l, y2_l], [x2_r, y2_r], [x1_r, y1_r]], np.int32)
            cv2.fillPoly(overlay, [pts], (0, 255, 0))
        
        # Draw centerline
        if self.lane_centerline is not None:
            x1, y1, x2, y2 = self.lane_centerline[0]
            cv2.line(overlay, (x1, y1), (x2, y2), (255, 100, 0), 5)
            
            # Draw target point
            cv2.circle(overlay, (x1, y1), 10, (255, 0, 0), -1)
        
        # Blend with transparency
        result = cv2.addWeighted(image, 0.65, overlay, 0.35, 0)
        
        return result


class ObjectDetector:
    """Enhanced object detection with better threat assessment"""
    
    def __init__(self, world, vehicle):
        self.world = world
        self.vehicle = vehicle
        self.detected_objects = []
        self.obstacle_warning = False
        self.threat_level = 0.0  # 0-1 scale
        
    def detect_objects(self, image):
        """Improved detection with threat scoring"""
        self.detected_objects = []
        self.obstacle_warning = False
        self.threat_level = 0.0
        
        vehicle_transform = self.vehicle.get_transform()
        vehicle_location = vehicle_transform.location
        vehicle_forward = vehicle_transform.get_forward_vector()
        
        actors = self.world.get_actors()
        
        # Detect vehicles
        vehicles = actors.filter('vehicle.*')
        for actor in vehicles:
            if actor.id == self.vehicle.id:
                continue
            
            actor_location = actor.get_location()
            distance = vehicle_location.distance(actor_location)
            
            # Check if in front (using dot product)
            to_actor = actor_location - vehicle_location
            dot_product = (vehicle_forward.x * to_actor.x + 
                          vehicle_forward.y * to_actor.y)
            
            if distance < 50.0 and dot_product > 0:  # In front
                self.detected_objects.append({
                    'type': 'vehicle',
                    'distance': distance,
                    'location': actor_location,
                    'in_path': dot_product > distance * 0.7
                })
                
                # Threat assessment
                if distance < 25.0 and dot_product > distance * 0.5:
                    self.obstacle_warning = True
                    self.threat_level = max(self.threat_level, 1.0 - distance / 25.0)
        
        # Detect pedestrians
        walkers = actors.filter('walker.pedestrian.*')
        for actor in walkers:
            actor_location = actor.get_location()
            distance = vehicle_location.distance(actor_location)
            
            to_actor = actor_location - vehicle_location
            dot_product = (vehicle_forward.x * to_actor.x + 
                          vehicle_forward.y * to_actor.y)
            
            if distance < 35.0 and dot_product > 0:
                self.detected_objects.append({
                    'type': 'pedestrian',
                    'distance': distance,
                    'location': actor_location,
                    'in_path': dot_product > distance * 0.6
                })
                
                if distance < 20.0 and dot_product > distance * 0.4:
                    self.obstacle_warning = True
                    self.threat_level = max(self.threat_level, 1.0 - distance / 20.0)
        
        return self._draw_detections(image)
    
    def _draw_detections(self, image):
        """Enhanced visualization with threat indicators"""
        height, width = image.shape[:2]
        
        # Draw detection summary
        info_y = 130
        
        # Threat level indicator
        if self.threat_level > 0:
            threat_color = (0, int(255 * (1 - self.threat_level)), int(255 * self.threat_level))
            cv2.rectangle(image, (10, info_y - 5), 
                         (int(10 + 200 * self.threat_level), info_y + 15),
                         threat_color, -1)
            cv2.putText(image, f"Threat: {self.threat_level:.2f}", 
                       (10, info_y + 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            info_y += 30
        
        # Draw top objects
        for obj in sorted(self.detected_objects, key=lambda x: x['distance'])[:5]:
            obj_type = obj['type'].upper()
            distance = obj['distance']
            in_path = obj['in_path']
            
            if distance < 15:
                color = (0, 0, 255)  # Red - immediate danger
            elif distance < 25:
                color = (0, 165, 255)  # Orange - warning
            else:
                color = (0, 255, 0)  # Green - safe
            
            marker = "!" if in_path else ""
            text = f"{marker}{obj_type}: {distance:.1f}m"
            
            cv2.putText(image, text, (10, info_y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
            info_y += 25
        
        return image


class TrafficLightDetector:
    """Enhanced traffic light detection with better accuracy"""
    
    def __init__(self):
        self.light_state = "UNKNOWN"
        self.state_history = deque(maxlen=7)  # Longer history
        self.confidence = 0.0
        self.distance_estimate = 0.0
        
    def detect_traffic_light(self, image):
        """Improved HSV-based detection"""
        hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
        
        # Enhanced color ranges
        red_lower1 = np.array([0, 100, 100])
        red_upper1 = np.array([10, 255, 255])
        red_lower2 = np.array([170, 100, 100])
        red_upper2 = np.array([180, 255, 255])
        
        yellow_lower = np.array([20, 100, 100])
        yellow_upper = np.array([30, 255, 255])
        
        green_lower = np.array([40, 50, 50])
        green_upper = np.array([80, 255, 255])
        
        # Create masks with morphological operations
        red_mask1 = cv2.inRange(hsv, red_lower1, red_upper1)
        red_mask2 = cv2.inRange(hsv, red_lower2, red_upper2)
        red_mask = cv2.bitwise_or(red_mask1, red_mask2)
        
        # Morphological closing to fill gaps
        kernel = np.ones((5, 5), np.uint8)
        red_mask = cv2.morphologyEx(red_mask, cv2.MORPH_CLOSE, kernel)
        
        yellow_mask = cv2.inRange(hsv, yellow_lower, yellow_upper)
        yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_CLOSE, kernel)
        
        green_mask = cv2.inRange(hsv, green_lower, green_upper)
        green_mask = cv2.morphologyEx(green_mask, cv2.MORPH_CLOSE, kernel)
        
        # Count pixels in upper half only (where lights are)
        height = image.shape[0]
        red_pixels = cv2.countNonZero(red_mask[:height//2, :])
        yellow_pixels = cv2.countNonZero(yellow_mask[:height//2, :])
        green_pixels = cv2.countNonZero(green_mask[:height//2, :])
        
        # Classification with adaptive threshold
        threshold = 80
        current_state = "UNKNOWN"
        max_pixels = max(red_pixels, yellow_pixels, green_pixels)
        
        if max_pixels > threshold:
            if red_pixels == max_pixels:
                current_state = "RED"
                self.confidence = min(red_pixels / 800.0, 1.0)
            elif yellow_pixels == max_pixels:
                current_state = "YELLOW"
                self.confidence = min(yellow_pixels / 600.0, 1.0)
            elif green_pixels == max_pixels:
                current_state = "GREEN"
                self.confidence = min(green_pixels / 800.0, 1.0)
        else:
            self.confidence = 0.0
        
        # Temporal smoothing with weighted voting
        self.state_history.append(current_state)
        
        # Count occurrences
        state_counts = {
            "RED": self.state_history.count("RED"),
            "YELLOW": self.state_history.count("YELLOW"),
            "GREEN": self.state_history.count("GREEN"),
            "UNKNOWN": self.state_history.count("UNKNOWN")
        }
        
        # Update if strong consensus
        max_count = max(state_counts.values())
        if max_count >= 4:  # Need 4/7 votes
            for state, count in state_counts.items():
                if count == max_count and state != "UNKNOWN":
                    self.light_state = state
                    break
        
        return self._draw_light_status(image)
    
    def _draw_light_status(self, image):
        """Enhanced visualization with larger display"""
        color_map = {
            "RED": (0, 0, 255),
            "YELLOW": (0, 255, 255),
            "GREEN": (0, 255, 0),
            "UNKNOWN": (128, 128, 128)
        }
        
        # Larger background box for readability
        cv2.rectangle(image, (5, 5), (380, 70), (0, 0, 0), -1)
        
        # Traffic light indicator circle
        light_center_x = 350
        light_center_y = 35
        cv2.circle(image, (light_center_x, light_center_y), 20, color_map.get(self.light_state, (128, 128, 128)), -1)
        cv2.circle(image, (light_center_x, light_center_y), 20, (255, 255, 255), 2)
        
        text = f"Traffic Light: {self.light_state}"
        color = color_map.get(self.light_state, (255, 255, 255))
        
        cv2.putText(image, text, (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        conf_text = f"Confidence: {self.confidence:.2f}"
        cv2.putText(image, conf_text, (10, 55), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        return image


class EnhancedDecisionFramework:
    """Improved decision framework with smooth control transitions"""
    
    def __init__(self):
        self.current_state = DrivingState.NORMAL
        self.previous_state = DrivingState.NORMAL
        self.recommended_speed = 30.0
        self.target_speed = 30.0
        self.steering_correction = 0.0
        
        # PID controllers
        self.steering_pid = PIDController(kp=0.015, ki=0.0, kd=0.008)
        self.speed_pid = PIDController(kp=0.5, ki=0.1, kd=0.2)
        
        # Smoothing filters
        self.speed_filter = SmoothingFilter(alpha=0.2)
        self.steering_filter = SmoothingFilter(alpha=0.4)
        
        # State transition timing
        self.state_timer = 0
        self.min_state_duration = 1.0  # seconds
        
        # Traffic light state machine
        self.yellow_light_timer = 0
        self.yellow_light_duration = 2.0  # Wait 2 seconds at yellow
        self.was_at_red_light = False
        
    def integrate_perception(self, lane_detector, object_detector, traffic_light_detector):
        """Enhanced integration with smooth transitions and traffic light state machine"""
        
        # State transition logic with hysteresis
        new_state = DrivingState.NORMAL
        current_time = time.time()
        
        # Traffic Light State Machine
        if traffic_light_detector.light_state == "RED" and traffic_light_detector.confidence > 0.5:
            new_state = DrivingState.RED_LIGHT
            self.target_speed = 0.0
            self.was_at_red_light = True
            self.yellow_light_timer = 0  # Reset yellow timer
            
        elif traffic_light_detector.light_state == "YELLOW" and traffic_light_detector.confidence > 0.5:
            # If we were at red light, wait 2 seconds at yellow before moving
            if self.was_at_red_light:
                if self.yellow_light_timer == 0:
                    self.yellow_light_timer = current_time
                
                elapsed = current_time - self.yellow_light_timer
                
                if elapsed < self.yellow_light_duration:
                    # Still waiting at yellow
                    new_state = DrivingState.YELLOW_LIGHT
                    self.target_speed = 0.0  # Stay stopped
                else:
                    # 2 seconds passed, start moving slowly
                    new_state = DrivingState.YELLOW_LIGHT
                    self.target_speed = 15.0
                    self.was_at_red_light = False
            else:
                # Regular yellow light (not from red)
                new_state = DrivingState.YELLOW_LIGHT
                self.target_speed = 15.0
                
        elif traffic_light_detector.light_state == "GREEN" and traffic_light_detector.confidence > 0.5:
            # Green light - go!
            self.was_at_red_light = False
            self.yellow_light_timer = 0
            new_state = DrivingState.NORMAL
            self.target_speed = 30.0
            
        # Priority for immediate obstacles (overrides traffic lights if very close)
        elif object_detector.obstacle_warning and object_detector.threat_level > 0.5:
            new_state = DrivingState.OBSTACLE_DETECTED
            self.target_speed = 10.0 * (1.0 - object_detector.threat_level)
            
        # Lane deviation (only if no traffic light issues)
        elif lane_detector.lane_detected and abs(lane_detector.lane_deviation) > 80:
            new_state = DrivingState.LANE_DEVIATION
            self.target_speed = 25.0
            
        # Normal driving
        else:
            new_state = DrivingState.NORMAL
            self.target_speed = 30.0
            self.was_at_red_light = False
            self.yellow_light_timer = 0
        
        # Update state with timing
        if new_state != self.current_state:
            self.previous_state = self.current_state
            self.current_state = new_state
            self.state_timer = current_time
            
            # Log state changes for traffic lights
            if new_state == DrivingState.RED_LIGHT:
                print("🔴 RED LIGHT - Stopping")
            elif new_state == DrivingState.YELLOW_LIGHT:
                if self.target_speed == 0.0:
                    print("🟡 YELLOW LIGHT - Waiting 2 seconds...")
                else:
                    print("🟡 YELLOW LIGHT - Preparing to move")
            elif new_state == DrivingState.NORMAL and traffic_light_detector.light_state == "GREEN":
                print("🟢 GREEN LIGHT - Moving")
        
        # Calculate steering correction using PID
        if lane_detector.lane_detected:
            # Normalize deviation (-1 to 1)
            normalized_deviation = lane_detector.lane_deviation / 320.0
            self.steering_correction = self.steering_pid.update(normalized_deviation)
        else:
            self.steering_correction = 0.0
            self.steering_pid.reset()
        
        # Smooth speed transition
        self.recommended_speed = self.speed_filter.update(self.target_speed)
        
        # Smooth steering
        self.steering_correction = self.steering_filter.update(self.steering_correction)
    
    def get_driving_command(self):
        """Return smoothed driving parameters"""
        return {
            'state': self.current_state.value,
            'speed': self.recommended_speed,
            'steering_correction': self.steering_correction
        }
    
    def apply_to_control(self, agent_control):
        """Apply decision framework to agent control with smooth blending"""
        
        # Speed adjustment based on state
        if self.current_state == DrivingState.RED_LIGHT:
            # Full stop at red light
            agent_control.throttle = 0.0
            agent_control.brake = 1.0
            
        elif self.current_state == DrivingState.YELLOW_LIGHT:
            if self.target_speed == 0.0:
                # Waiting at yellow (2 sec after red)
                agent_control.throttle = 0.0
                agent_control.brake = 0.8
            else:
                # Yellow light - slow down or prepare to go
                agent_control.throttle = 0.4
                agent_control.brake = 0.0
            
        elif self.current_state == DrivingState.OBSTACLE_DETECTED:
            # Slow down for obstacles
            agent_control.throttle = 0.2
            agent_control.brake = 0.6
            
        elif self.current_state == DrivingState.LANE_DEVIATION:
            # Maintain speed but correct steering
            # Don't interfere with throttle, just steer
            agent_control.steer += self.steering_correction * 0.6
            agent_control.steer = np.clip(agent_control.steer, -0.8, 0.8)
            
        elif self.current_state == DrivingState.NORMAL:
            # Normal driving - gentle lane keeping with minimal interference
            # Keep agent's throttle for movement
            if abs(self.steering_correction) > 0.05:
                agent_control.steer += self.steering_correction * 0.2
                agent_control.steer = np.clip(agent_control.steer, -0.5, 0.5)
            
            # Ensure we have some throttle to move
            if agent_control.throttle < 0.3:
                agent_control.throttle = 0.5
        
        return agent_control


class PerformanceMonitor:
    """Enhanced performance tracking"""
    
    def __init__(self):
        self.frame_times = deque(maxlen=30)
        self.fps = 0.0
        self.avg_fps = 0.0
        self.fps_history = deque(maxlen=100)
        
    def update(self, frame_time):
        """Update performance metrics"""
        self.frame_times.append(frame_time)
        if len(self.frame_times) > 0:
            avg_time = sum(self.frame_times) / len(self.frame_times)
            self.fps = 1.0 / avg_time if avg_time > 0 else 0.0
            self.fps_history.append(self.fps)
            self.avg_fps = sum(self.fps_history) / len(self.fps_history)
    
    def draw_metrics(self, image, lane_detector, object_detector, decision_framework):
        """Enhanced metrics display"""
        # Semi-transparent background
        overlay = image.copy()
        cv2.rectangle(overlay, (5, 250), (320, 430), (0, 0, 0), -1)
        image = cv2.addWeighted(image, 0.7, overlay, 0.3, 0)
        
        y_pos = 275
        
        # FPS with quality indicator
        fps_color = (0, 255, 0) if self.fps > 15 else (0, 165, 255) if self.fps > 10 else (0, 0, 255)
        cv2.putText(image, f"FPS: {self.fps:.1f} (avg: {self.avg_fps:.1f})", 
                   (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, fps_color, 2)
        y_pos += 25
        
        # Lane confidence
        conf_color = (0, 255, 0) if lane_detector.detection_confidence > 0.7 else (0, 165, 255)
        cv2.putText(image, f"Lane Conf: {lane_detector.detection_confidence:.2f}", 
                   (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.6, conf_color, 2)
        y_pos += 25
        
        # Object count with threat
        obj_count = len(object_detector.detected_objects)
        threat_text = f"Objects: {obj_count} (threat: {object_detector.threat_level:.2f})"
        obj_color = (0, 255, 0) if object_detector.threat_level < 0.3 else (0, 0, 255)
        cv2.putText(image, threat_text, (10, y_pos), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, obj_color, 2)
        y_pos += 25
        
        # Driving state
        state_text = f"State: {decision_framework.current_state.value}"
        state_color = (0, 255, 0) if decision_framework.current_state == DrivingState.NORMAL else (0, 165, 255)
        cv2.putText(image, state_text, (10, y_pos), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, state_color, 2)
        y_pos += 25
        
        # Yellow light timer (if applicable)
        if decision_framework.yellow_light_timer > 0:
            elapsed = time.time() - decision_framework.yellow_light_timer
            remaining = max(0, decision_framework.yellow_light_duration - elapsed)
            timer_text = f"Yellow Wait: {remaining:.1f}s"
            cv2.putText(image, timer_text, (10, y_pos), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
            y_pos += 25
        
        # Speed recommendation
        speed_text = f"Speed: {decision_framework.recommended_speed:.0f} km/h"
        cv2.putText(image, speed_text, (10, y_pos), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        y_pos += 25
        
        # Steering correction
        steer_text = f"Steering: {decision_framework.steering_correction:.3f}"
        cv2.putText(image, steer_text, (10, y_pos), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        return image


def setup_camera(world, vehicle):
    """Setup camera with optimal resolution"""
    blueprint_library = world.get_blueprint_library()
    camera_bp = blueprint_library.find('sensor.camera.rgb')
    
    camera_bp.set_attribute('image_size_x', '640')
    camera_bp.set_attribute('image_size_y', '480')
    camera_bp.set_attribute('fov', '90')
    
    spawn_point = carla.Transform(
        carla.Location(x=2.0, z=1.5),
        carla.Rotation(pitch=-10)
    )
    
    camera = world.spawn_actor(camera_bp, spawn_point, attach_to=vehicle)
    print("📷 Camera attached (640x480 @ 90° FOV)")
    return camera


def process_frame(image, lane_detector, object_detector, traffic_light_detector,
                  decision_framework, performance_monitor, frame_start_time):
    """Main perception pipeline"""
    array = np.frombuffer(image.raw_data, dtype=np.uint8)
    array = array.reshape((image.height, image.width, 4))
    frame = array[:, :, :3].copy()
    
    # Perception modules
    frame = lane_detector.detect_lanes(frame)
    frame = object_detector.detect_objects(frame)
    frame = traffic_light_detector.detect_traffic_light(frame)
    
    # Decision integration
    decision_framework.integrate_perception(lane_detector, object_detector, traffic_light_detector)
    
    # Performance monitoring
    frame_time = time.time() - frame_start_time
    performance_monitor.update(frame_time)
    frame = performance_monitor.draw_metrics(frame, lane_detector, object_detector, decision_framework)
    
    # Deviation display
    if lane_detector.lane_detected:
        dev_text = f"Lane Deviation: {lane_detector.lane_deviation:.1f}px"
        dev_color = (0, 255, 0) if abs(lane_detector.lane_deviation) < 40 else (0, 165, 255)
        cv2.putText(frame, dev_text, (10, 90), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, dev_color, 2)
    
    # Bottom status bar - Current Action
    height, width = frame.shape[:2]
    cv2.rectangle(frame, (0, height - 50), (width, height), (0, 0, 0), -1)
    
    # Determine action message
    if decision_framework.current_state == DrivingState.RED_LIGHT:
        action_text = "🛑 STOPPED AT RED LIGHT"
        action_color = (0, 0, 255)
    elif decision_framework.current_state == DrivingState.YELLOW_LIGHT:
        if decision_framework.target_speed == 0.0:
            elapsed = time.time() - decision_framework.yellow_light_timer
            remaining = max(0, decision_framework.yellow_light_duration - elapsed)
            action_text = f"⏳ WAITING AT YELLOW ({remaining:.1f}s remaining)"
            action_color = (0, 255, 255)
        else:
            action_text = "⚠️ YELLOW - STARTING TO MOVE"
            action_color = (0, 255, 255)
    elif decision_framework.current_state == DrivingState.OBSTACLE_DETECTED:
        action_text = "⚠️ OBSTACLE DETECTED - SLOWING DOWN"
        action_color = (0, 165, 255)
    elif decision_framework.current_state == DrivingState.NORMAL:
        action_text = f"✅ MOVING - {decision_framework.recommended_speed:.0f} km/h"
        action_color = (0, 255, 0)
    else:
        action_text = "🚗 DRIVING"
        action_color = (255, 255, 255)
    
    cv2.putText(frame, action_text, (10, height - 15), 
               cv2.FONT_HERSHEY_SIMPLEX, 0.8, action_color, 2)
    
    return frame


def spawn_vehicle(world):
    """Spawn vehicle"""
    blueprint_library = world.get_blueprint_library()
    vehicle_bp = blueprint_library.find('vehicle.lincoln.mkz2017')
    
    if vehicle_bp.has_attribute('color'):
        vehicle_bp.set_attribute('color', '255,255,255')  # White for visibility
    
    spawn_points = world.get_map().get_spawn_points()
    if not spawn_points:
        return None
    
    for _ in range(10):
        spawn_point = random.choice(spawn_points)
        vehicle = world.try_spawn_actor(vehicle_bp, spawn_point)
        if vehicle is not None:
            print(f"✅ Spawned vehicle: {vehicle.type_id}")
            return vehicle
    
    return None


def set_spectator_view(world, vehicle):
    """Smooth spectator camera"""
    spectator = world.get_spectator()
    transform = vehicle.get_transform()
    
    offset = carla.Location(x=-7.0, z=3.5)
    cam_location = transform.transform(offset)
    
    cam_rotation = carla.Rotation(
        pitch=-12.0,
        yaw=transform.rotation.yaw,
        roll=0.0
    )
    
    spectator.set_transform(carla.Transform(cam_location, cam_rotation))


def main():
    camera = None
    vehicle = None
    agent = None
    latest_frame = [None]
    frame_start_time = [time.time()]
    
    client = carla.Client('localhost', 2000)
    client.set_timeout(10.0)
    world = client.get_world()
    
    try:
        print("\n" + "="*70)
        print("🚗 ENHANCED MODULAR CV SYSTEM FOR AUTONOMOUS DRIVING")
        print("="*70)
        
        vehicle = spawn_vehicle(world)
        if not vehicle:
            print("❌ Could not spawn vehicle")
            return
        
        camera = setup_camera(world, vehicle)
        
        print("\n📊 Initializing Enhanced Perception Modules:")
        lane_detector = LaneDetector()
        print("  ✓ Lane Detection (CLAHE + RANSAC + Temporal Smoothing)")
        
        object_detector = ObjectDetector(world, vehicle)
        print("  ✓ Object Detection (Threat Assessment)")
        
        traffic_light_detector = TrafficLightDetector()
        print("  ✓ Traffic Light (Morphological + Weighted Voting)")
        
        decision_framework = EnhancedDecisionFramework()
        print("  ✓ Decision Framework (PID Control + Smooth Transitions)")
        
        performance_monitor = PerformanceMonitor()
        print("  ✓ Performance Monitor")
        
        # Setup agent with moderate speed for smooth movement
        agent = BasicAgent(vehicle, target_speed=40)
        print("  ✓ BasicAgent (40 km/h target speed)")
        
        spawn_points = world.get_map().get_spawn_points()
        if len(spawn_points) > 1:
            destination = random.choice(spawn_points).location
        else:
            destination = vehicle.get_transform().location
            destination.x += 100.0
        
        agent.set_destination((destination.x, destination.y, destination.z))
        
        print(f"\n🎯 Destination: ({destination.x:.1f}, {destination.y:.1f})")
        print("🚘 System Active - Smooth Control Enabled")
        print("📹 Press 'Q' or Ctrl+C to exit")
        print("="*70 + "\n")
        
        def camera_callback(image):
            frame_start_time[0] = time.time()
            latest_frame[0] = process_frame(
                image, lane_detector, object_detector, traffic_light_detector,
                decision_framework, performance_monitor, frame_start_time[0]
            )
        
        camera.listen(camera_callback)
        
        # Main control loop
        while True:
            try:
                # Get base control from agent
                control = agent.run_step()
                
                # Apply decision framework (smooth corrections)
                control = decision_framework.apply_to_control(control)
                
                # Apply control
                vehicle.apply_control(control)
                set_spectator_view(world, vehicle)
                
                # Display
                if latest_frame[0] is not None:
                    cv2.imshow('Enhanced Modular CV System', latest_frame[0])
                    
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        print("\n🛑 Shutting down...")
                        break
                
                time.sleep(0.03)  # ~30Hz control loop
                
            except Exception as e:
                print(f"⚠️  {e}")
                time.sleep(0.1)
                continue
    
    except KeyboardInterrupt:
        print("\n🛑 Keyboard interrupt")
    
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
    
    finally:
        print("\n🧹 Cleanup...")
        cv2.destroyAllWindows()
        
        if camera is not None:
            try:
                camera.stop()
                camera.destroy()
                print("📷 Camera destroyed")
            except:
                pass
        
        if vehicle is not None:
            try:
                vehicle.destroy()
                print("🚗 Vehicle destroyed")
            except:
                pass
        
        print("✅ System shutdown complete!\n")


if __name__ == "__main__":
    main()