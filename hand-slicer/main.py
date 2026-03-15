from __future__ import annotations

import json
import math
import os
import random
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence, Tuple

import pygame


os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "2")


WIDTH = 1280
HEIGHT = 720
FPS = 60
ROUND_TIME = 60

BG_COLOR = (11, 16, 32)
PANEL_COLOR = (16, 24, 43, 220)
WHITE = (245, 247, 255)
CYAN = (0, 229, 255)
PINK = (255, 51, 102)
RED = (255, 70, 70)
GOLD = (255, 205, 90)
SOFT_BLUE = (138, 180, 248)
MINT = (118, 255, 214)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]

KNIFE_TIP_INDEXES = (8, 12, 16)


@dataclass(frozen=True)
class AssetPaths:
    leaderboard: Path = Path("leaderboard.json")
    model_dir: Path = Path("models")
    hand_model: Path = Path("models/hand_landmarker.task")
    hand_model_url: str = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"


@dataclass
class FontSet:
    big: pygame.font.Font
    medium: pygame.font.Font
    small: pygame.font.Font
    tiny: pygame.font.Font


@dataclass
class GameSession:
    player_name: str = "Anonymous"
    score: int = 0
    time_left: float = ROUND_TIME
    flash_ticks: int = 0
    spawn_timer: float = 0.0
    spawn_interval: float = 60.0
    slash_strength: float = 0.0


def clamp(value: float, lower: float, upper: float) -> float:
    return max(lower, min(upper, value))


def point_distance_to_segment(point: pygame.Vector2, start: pygame.Vector2, end: pygame.Vector2) -> float:
    segment = end - start
    segment_length_sq = segment.length_squared()
    if segment_length_sq == 0:
        return (point - start).length()
    t = clamp((point - start).dot(segment) / segment_length_sq, 0.0, 1.0)
    projection = start + segment * t
    return (point - projection).length()


def draw_text(
    surface: pygame.Surface,
    text: str,
    font: pygame.font.Font,
    color: Tuple[int, int, int],
    pos: Tuple[int, int],
    center: bool = False,
) -> pygame.Rect:
    rendered = font.render(text, True, color)
    rect = rendered.get_rect()
    if center:
        rect.center = pos
    else:
        rect.topleft = pos
    surface.blit(rendered, rect)
    return rect


class AssetManager:
    def __init__(self, paths: AssetPaths) -> None:
        self.paths = paths

    def ensure_hand_model(self) -> Path:
        self.paths.model_dir.mkdir(parents=True, exist_ok=True)
        if self.paths.hand_model.exists():
            return self.paths.hand_model
        urllib.request.urlretrieve(self.paths.hand_model_url, self.paths.hand_model)
        return self.paths.hand_model

    def load_fonts(self) -> FontSet:
        return FontSet(
            big=pygame.font.SysFont("verdana", 72, bold=True),
            medium=pygame.font.SysFont("verdana", 36, bold=True),
            small=pygame.font.SysFont("verdana", 24),
            tiny=pygame.font.SysFont("verdana", 18),
        )


class LeaderboardStore:
    def __init__(self, path: Path) -> None:
        self.path = path

    def load(self) -> List[dict]:
        if not self.path.exists():
            return []
        try:
            return json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []

    def save_score(self, leaderboard: List[dict], player_name: str, score: int) -> List[dict]:
        updated = [*leaderboard, {"name": player_name, "score": score}]
        updated.sort(key=lambda entry: entry["score"], reverse=True)
        updated = updated[:5]
        self.path.write_text(json.dumps(updated, indent=2), encoding="utf-8")
        return updated


def draw_chip(
    surface: pygame.Surface,
    text: str,
    font: pygame.font.Font,
    bg_color: Tuple[int, int, int, int],
    fg_color: Tuple[int, int, int],
    rect: pygame.Rect,
) -> None:
    chip = pygame.Surface(rect.size, pygame.SRCALPHA)
    pygame.draw.rect(chip, bg_color, chip.get_rect(), border_radius=999)
    pygame.draw.rect(chip, (255, 255, 255, 40), chip.get_rect(), 1, border_radius=999)
    surface.blit(chip, rect)
    draw_text(surface, text, font, fg_color, rect.center, center=True)


class HandTracker:
    def __init__(self, width: int, height: int, assets: AssetManager) -> None:
        self.width = width
        self.height = height
        self.assets = assets
        self.available = False
        self.error: Optional[str] = None
        self.capture = None
        self.landmarker = None
        self.cv2 = None
        self.mp = None
        self.vision = None
        self.base_options = None
        self.frame_surface: Optional[pygame.Surface] = None
        self.last_timestamp_ms = 0
        self.last_perf_time = time.perf_counter()

        try:
            import cv2  # type: ignore
            import mediapipe as mp  # type: ignore
            from mediapipe.tasks.python import vision  # type: ignore
        except ImportError:
            self.error = "Mouse mode active. Install opencv-python and mediapipe for webcam slicing."
            return

        self.cv2 = cv2
        self.mp = mp
        self.vision = vision
        self.base_options = mp.tasks.BaseOptions

        try:
            model_path = self.assets.ensure_hand_model()
            options = vision.HandLandmarkerOptions(
                base_options=self.base_options(model_asset_path=str(model_path)),
                running_mode=vision.RunningMode.VIDEO,
                num_hands=2,
                min_hand_detection_confidence=0.45,
                min_hand_presence_confidence=0.45,
                min_tracking_confidence=0.45,
            )
            self.landmarker = vision.HandLandmarker.create_from_options(options)
        except Exception as error:
            self.error = f"Mouse mode active. Hand model could not load: {error}"
            return

        if sys.platform.startswith("win") and hasattr(cv2, "CAP_DSHOW"):
            self.capture = cv2.VideoCapture(0, cv2.CAP_DSHOW)
        else:
            self.capture = cv2.VideoCapture(0)

        if (not self.capture or not self.capture.isOpened()) and sys.platform.startswith("win"):
            if self.capture:
                self.capture.release()
            self.capture = cv2.VideoCapture(0)

        if not self.capture or not self.capture.isOpened():
            self.error = "Mouse mode active. Webcam could not be opened."
            if self.capture:
                self.capture.release()
            self.capture = None
            return

        self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.available = True

    def get_frame_and_hands(self) -> Tuple[Optional[pygame.Surface], List[Optional[List[pygame.Vector2]]]]:
        if not self.available or not self.capture or not self.cv2 or not self.mp or not self.landmarker:
            return None, [None, None]

        success, frame = self.capture.read()
        if not success:
            return self.frame_surface, [None, None]

        frame = self.cv2.flip(frame, 1)
        frame = self.cv2.resize(frame, (self.width, self.height))
        rgb_frame = self.cv2.cvtColor(frame, self.cv2.COLOR_BGR2RGB)
        mp_image = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb_frame)
        now = time.perf_counter()
        delta_ms = max(1, int((now - self.last_perf_time) * 1000))
        self.last_perf_time = now
        self.last_timestamp_ms += delta_ms
        results = self.landmarker.detect_for_video(mp_image, self.last_timestamp_ms)

        frame_for_surface = self.cv2.transpose(rgb_frame)
        self.frame_surface = pygame.transform.flip(
            pygame.surfarray.make_surface(frame_for_surface),
            True,
            False,
        )

        detected_hands: List[Optional[List[pygame.Vector2]]] = [None, None]
        fallback_slot = 0
        if results.hand_landmarks:
            handedness_list = results.handedness or []
            for hand_index, hand_landmarks in enumerate(results.hand_landmarks):
                points = []
                for landmark in hand_landmarks:
                    points.append(pygame.Vector2(landmark.x * self.width, landmark.y * self.height))
                slot = None
                if hand_index < len(handedness_list) and handedness_list[hand_index]:
                    label = (handedness_list[hand_index][0].category_name or "").lower()
                    if label == "left":
                        slot = 0
                    elif label == "right":
                        slot = 1

                if slot is None:
                    while fallback_slot < len(detected_hands) and detected_hands[fallback_slot] is not None:
                        fallback_slot += 1
                    if fallback_slot < len(detected_hands):
                        slot = fallback_slot

                if slot is not None and 0 <= slot < len(detected_hands):
                    detected_hands[slot] = points

        return self.frame_surface, detected_hands

    def close(self) -> None:
        if self.landmarker:
            self.landmarker.close()
        if self.capture:
            self.capture.release()


@dataclass
class Particle:
    pos: pygame.Vector2
    velocity: pygame.Vector2
    color: Tuple[int, int, int]
    size: float
    life: float
    decay: float

    def update(self) -> None:
        self.pos += self.velocity
        self.life -= self.decay

    def draw(self, surface: pygame.Surface) -> None:
        if self.life <= 0:
            return
        alpha = int(clamp(self.life, 0, 1) * 255)
        particle_surface = pygame.Surface((int(self.size * 4), int(self.size * 4)), pygame.SRCALPHA)
        pygame.draw.circle(
            particle_surface,
            (*self.color, alpha),
            (particle_surface.get_width() // 2, particle_surface.get_height() // 2),
            int(self.size),
        )
        surface.blit(
            particle_surface,
            (self.pos.x - particle_surface.get_width() / 2, self.pos.y - particle_surface.get_height() / 2),
        )


class GameObject:
    def __init__(self, x: float, y: float, radius: int, obj_type: str) -> None:
        self.pos = pygame.Vector2(x, y)
        self.radius = radius
        self.velocity = pygame.Vector2((random.random() - 0.5) * 4, -(random.random() * 3 + 6))
        self.gravity = 0.08
        self.type = obj_type
        self.active = True
        self.sliced = False
        self.color = self.random_fruit_color() if obj_type == "fruit" else (55, 55, 65)
        self.rotation = random.uniform(-0.4, 0.4)
        self.rot_speed = (random.random() - 0.5) * 0.18
        self.slice_life = 20
        self.label = random.choice(["APPLE", "MELON", "BANANA", "MANGO", "KIWI"]) if obj_type == "fruit" else "BOMB"

    @staticmethod
    def random_fruit_color() -> Tuple[int, int, int]:
        palette = [
            (255, 99, 132),
            (255, 159, 67),
            (255, 205, 86),
            (75, 192, 120),
            (54, 162, 235),
        ]
        return random.choice(palette)

    def update(self) -> None:
        self.pos += self.velocity
        self.velocity.y += self.gravity
        self.rotation += self.rot_speed

        if self.sliced:
            self.slice_life -= 1
            if self.slice_life <= 0:
                self.active = False
                return

        if self.pos.y > HEIGHT + self.radius:
            self.active = False

        if self.pos.x < self.radius or self.pos.x > WIDTH - self.radius:
            self.velocity.x *= -1
            self.pos.x = clamp(self.pos.x, self.radius, WIDTH - self.radius)

    def draw(self, surface: pygame.Surface, font: pygame.font.Font) -> None:
        if not self.active:
            return

        if not self.sliced:
            shadow_pos = (self.pos.x + 6, self.pos.y + 8)
            pygame.draw.circle(surface, (0, 0, 0, 90), shadow_pos, self.radius + 4)
            glow_surface = pygame.Surface((self.radius * 4, self.radius * 4), pygame.SRCALPHA)
            glow_color = (*((255, 80, 120) if self.type == "bomb" else self.color), 70)
            pygame.draw.circle(
                glow_surface,
                glow_color,
                (glow_surface.get_width() // 2, glow_surface.get_height() // 2),
                self.radius + 18,
            )
            surface.blit(glow_surface, glow_surface.get_rect(center=self.pos))
            outline = PINK if self.type == "bomb" else WHITE
            highlight = tuple(min(channel + 40, 255) for channel in self.color)
            pygame.draw.circle(surface, outline, self.pos, self.radius, 4)
            pygame.draw.circle(surface, self.color, self.pos, self.radius)
            pygame.draw.circle(surface, highlight, (self.pos.x - self.radius // 3, self.pos.y - self.radius // 3), self.radius // 3)
            text_color = BG_COLOR if self.type == "fruit" else WHITE
            text = font.render(self.label, True, text_color)
            surface.blit(text, text.get_rect(center=self.pos))
            return

        alpha = int(clamp(self.slice_life / 20, 0, 1) * 255)
        half_surface = pygame.Surface((self.radius * 2 + 30, self.radius * 2 + 30), pygame.SRCALPHA)
        center = pygame.Vector2(half_surface.get_width() / 2, half_surface.get_height() / 2)
        left_color = (*self.color, alpha)
        right_color = (*self.color, alpha)

        pygame.draw.circle(half_surface, left_color, (int(center.x - 10), int(center.y)), self.radius)
        pygame.draw.circle(half_surface, right_color, (int(center.x + 10), int(center.y)), self.radius)
        pygame.draw.line(half_surface, (255, 255, 255, alpha), (center.x, center.y - self.radius), (center.x, center.y + self.radius), 4)
        surface.blit(half_surface, half_surface.get_rect(center=self.pos))


class TextInput:
    def __init__(self, rect: pygame.Rect, font: pygame.font.Font) -> None:
        self.rect = rect
        self.font = font
        self.value = ""
        self.active = True

    def handle_event(self, event: pygame.event.Event) -> bool:
        if event.type == pygame.MOUSEBUTTONDOWN:
            self.active = self.rect.collidepoint(event.pos)
        if event.type == pygame.KEYDOWN and self.active:
            if event.key == pygame.K_BACKSPACE:
                self.value = self.value[:-1]
            elif event.key == pygame.K_RETURN:
                return True
            elif len(self.value) < 15 and event.unicode.isprintable():
                self.value += event.unicode
        return False

    def draw(self, surface: pygame.Surface) -> None:
        fill = (255, 255, 255, 22)
        border = CYAN if self.active else (255, 255, 255, 80)
        pygame.draw.rect(surface, fill, self.rect, border_radius=24)
        pygame.draw.rect(surface, border, self.rect, 2, border_radius=24)
        content = self.value or "Enter your name"
        color = WHITE if self.value else (180, 190, 210)
        text = self.font.render(content, True, color)
        surface.blit(text, text.get_rect(center=self.rect.center))


class Button:
    def __init__(self, rect: pygame.Rect, label: str, font: pygame.font.Font) -> None:
        self.rect = rect
        self.label = label
        self.font = font

    def was_clicked(self, event: pygame.event.Event) -> bool:
        return event.type == pygame.MOUSEBUTTONDOWN and self.rect.collidepoint(event.pos)

    def draw(self, surface: pygame.Surface) -> None:
        hovered = self.rect.collidepoint(pygame.mouse.get_pos())
        top = (255, 85, 136) if hovered else PINK
        bottom = (255, 132, 90) if hovered else (255, 107, 139)
        button_surface = pygame.Surface(self.rect.size, pygame.SRCALPHA)
        for y in range(self.rect.height):
            ratio = y / max(1, self.rect.height - 1)
            color = tuple(int(top[i] + (bottom[i] - top[i]) * ratio) for i in range(3))
            pygame.draw.line(button_surface, color, (0, y), (self.rect.width, y))
        pygame.draw.rect(button_surface, WHITE, button_surface.get_rect(), 2, border_radius=28)
        surface.blit(button_surface, self.rect)
        text = self.font.render(self.label, True, WHITE)
        surface.blit(text, text.get_rect(center=self.rect.center))


class HandSlicerGame:
    def __init__(self) -> None:
        pygame.init()
        pygame.display.set_caption("Hand Slicer PyGame")
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()
        self.paths = AssetPaths()
        self.assets = AssetManager(self.paths)
        self.fonts = self.assets.load_fonts()
        self.store = LeaderboardStore(self.paths.leaderboard)

        self.hand_tracker: Optional[HandTracker] = None
        self.state = "start"
        self.session = GameSession()
        self.game_over_ticks = 0
        self.hand_paths: List[List[Sequence[pygame.Vector2]]] = [[], []]
        self.knife_paths: List[List[pygame.Vector2]] = [[], []]
        self.mouse_path: List[pygame.Vector2] = []
        self.game_objects: List[GameObject] = []
        self.particles: List[Particle] = []
        self.frame_surface: Optional[pygame.Surface] = None
        self.tracker_status = "Press Enter or click Start Game."
        self.tracker_error: Optional[str] = None
        self.input_box = TextInput(pygame.Rect(WIDTH // 2 - 180, HEIGHT // 2 - 10, 360, 52), self.fonts.small)
        self.start_button = Button(pygame.Rect(WIDTH // 2 - 130, HEIGHT // 2 + 70, 260, 64), "Start Game", self.fonts.small)
        self.restart_button = Button(pygame.Rect(WIDTH // 2 - 130, HEIGHT // 2 + 220, 260, 64), "Try Again", self.fonts.small)
        self.leaderboard = self.store.load()

    def reset_round(self) -> None:
        self.session.score = 0
        self.session.time_left = ROUND_TIME
        self.session.flash_ticks = 0
        self.session.spawn_timer = 0.0
        self.session.spawn_interval = 60.0
        self.hand_paths = [[], []]
        self.knife_paths = [[], []]
        self.mouse_path = []
        self.game_objects = []
        self.particles = []
        self.session.slash_strength = 0.0

    def start_game(self) -> None:
        self.session.player_name = self.input_box.value.strip() or "Anonymous"
        self.reset_round()
        self.ensure_tracker()
        self.state = "playing"

    def end_game(self) -> None:
        self.state = "game_over"
        self.game_over_ticks = pygame.time.get_ticks()
        self.leaderboard = self.store.save_score(self.leaderboard, self.session.player_name, self.session.score)

    def ensure_tracker(self) -> None:
        if self.hand_tracker is not None:
            return

        self.tracker_status = "Starting webcam tracking..."
        try:
            tracker = HandTracker(WIDTH, HEIGHT, self.assets)
        except Exception as error:
            tracker = None
            self.tracker_status = "Mouse slicing mode active."
            self.tracker_error = f"Webcam tracking failed to start: {error}"

        if tracker is None:
            self.hand_tracker = None
            return

        self.hand_tracker = tracker

        if tracker.available:
            self.tracker_status = "OpenCV webcam hand tracking active."
            self.tracker_error = None
        else:
            self.tracker_status = "Mouse slicing mode active."
            self.tracker_error = tracker.error

    def create_explosion(self, position: pygame.Vector2, color: Tuple[int, int, int]) -> None:
        for _ in range(20):
            velocity = pygame.Vector2(random.uniform(-7, 7), random.uniform(-7, 7))
            self.particles.append(
                Particle(
                    pos=position.copy(),
                    velocity=velocity,
                    color=color,
                    size=random.uniform(3, 7),
                    life=1.0,
                    decay=random.uniform(0.03, 0.08),
                )
            )

    def lose_points(self) -> None:
        self.session.score = max(0, self.session.score - 50)
        self.session.flash_ticks = 6

    def spawn_object(self) -> None:
        x = random.randint(60, WIDTH - 60)
        y = HEIGHT + 40
        obj_type = "bomb" if random.random() > 0.85 else "fruit"
        self.game_objects.append(GameObject(x, y, 38, obj_type))

    def update_objects(self) -> None:
        self.session.spawn_timer += 1
        if self.session.spawn_timer >= self.session.spawn_interval:
            self.spawn_object()
            self.session.spawn_timer = 0
            if self.session.spawn_interval > 20:
                self.session.spawn_interval -= 0.15

        for obj in self.game_objects:
            obj.update()
        self.game_objects = [obj for obj in self.game_objects if obj.active]

        for particle in self.particles:
            particle.update()
        self.particles = [particle for particle in self.particles if particle.life > 0]

    def update_mouse_path(self) -> None:
        if pygame.mouse.get_pressed()[0]:
            self.mouse_path.append(pygame.Vector2(pygame.mouse.get_pos()))
            self.mouse_path = self.mouse_path[-6:]
        else:
            self.mouse_path = []

    def detect_slices(self, hand_history: Sequence[Sequence[pygame.Vector2]]) -> None:
        if len(hand_history) < 2:
            return

        prev_hand = hand_history[-2]
        current_hand = hand_history[-1]
        for obj in self.game_objects:
            if not obj.active or obj.sliced:
                continue

            sliced = any((obj.pos - point).length() < obj.radius for point in current_hand)
            if not sliced:
                for prev_point, current_point in zip(prev_hand, current_hand):
                    if point_distance_to_segment(obj.pos, prev_point, current_point) <= obj.radius:
                        sliced = True
                        break

            if not sliced:
                for start_idx, end_idx in HAND_CONNECTIONS:
                    if point_distance_to_segment(obj.pos, current_hand[start_idx], current_hand[end_idx]) <= obj.radius:
                        sliced = True
                        break

            if sliced:
                self.slice_object(obj)

    def compute_knife_point(self, hand: Sequence[pygame.Vector2]) -> pygame.Vector2:
        tip_points = [hand[index] for index in KNIFE_TIP_INDEXES]
        fingertip_mid = (tip_points[0] + tip_points[1] + tip_points[2]) / len(tip_points)
        return fingertip_mid

    def smooth_knife_point(self, hand_index: int, knife_point: pygame.Vector2) -> pygame.Vector2:
        history = self.knife_paths[hand_index]
        if not history:
            return knife_point
        previous = history[-1]
        return previous.lerp(knife_point, 0.42)

    def detect_knife_slices(self, knife_history: Sequence[pygame.Vector2], hand: Sequence[pygame.Vector2]) -> float:
        if len(knife_history) < 2:
            return 0.0

        previous_point = knife_history[-2]
        current_point = knife_history[-1]
        motion = current_point - previous_point
        speed = motion.length()
        if speed < 10:
            return speed

        wrist = hand[0]
        index_tip = hand[8]
        finger_span = (index_tip - wrist).length()
        blade_width = clamp(finger_span * 0.11 + speed * 0.08, 10, 22)
        cut_extension = motion.normalize() * min(speed * 0.25, 30)
        cut_start = previous_point - cut_extension * 0.2
        cut_end = current_point + cut_extension
        cut_anything = False
        for obj in self.game_objects:
            if not obj.active or obj.sliced:
                continue

            dist_to_blade = point_distance_to_segment(obj.pos, cut_start, cut_end)
            if dist_to_blade <= obj.radius + blade_width:
                self.slice_object(obj)
                cut_anything = True

        return speed if cut_anything else speed * 0.65

    def detect_mouse_slices(self) -> None:
        if len(self.mouse_path) < 2:
            return

        for obj in self.game_objects:
            if not obj.active or obj.sliced:
                continue

            for start, end in zip(self.mouse_path[:-1], self.mouse_path[1:]):
                if point_distance_to_segment(obj.pos, start, end) <= obj.radius:
                    self.slice_object(obj)
                    break

    def slice_object(self, obj: GameObject) -> None:
        obj.sliced = True
        obj.velocity.x *= 0.5
        obj.velocity.y = 0
        obj.gravity = 1.0

        if obj.type == "fruit":
            self.session.score += 10
            self.create_explosion(obj.pos, obj.color)
        else:
            self.create_explosion(obj.pos, RED)
            self.lose_points()

    def update_timer(self) -> None:
        self.session.time_left -= 1 / FPS
        if self.session.time_left <= 0:
            self.session.time_left = 0
            self.end_game()

    def process_hand_tracking(self) -> None:
        if not self.hand_tracker:
            self.frame_surface = None
            self.hand_paths = [[], []]
            self.knife_paths = [[], []]
            return

        self.frame_surface, hands = self.hand_tracker.get_frame_and_hands()
        strongest_slash = 0.0
        for index in range(len(self.hand_paths)):
            hand_points = hands[index] if index < len(hands) else None
            if hand_points:
                self.hand_paths[index].append(hand_points)
                self.hand_paths[index] = self.hand_paths[index][-5:]
                knife_point = self.compute_knife_point(hand_points)
                knife_point = self.smooth_knife_point(index, knife_point)
                self.knife_paths[index].append(knife_point)
                self.knife_paths[index] = self.knife_paths[index][-6:]
            else:
                self.hand_paths[index] = []
                self.knife_paths[index] = []

        for index, history in enumerate(self.hand_paths):
            if history:
                strongest_slash = max(strongest_slash, self.detect_knife_slices(self.knife_paths[index], history[-1]))
        self.session.slash_strength = strongest_slash

    def draw_background(self) -> None:
        self.screen.fill(BG_COLOR)
        if self.frame_surface:
            self.screen.blit(self.frame_surface, (0, 0))
            overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
            overlay.fill((7, 10, 18, 95))
            self.screen.blit(overlay, (0, 0))
        else:
            for i in range(0, HEIGHT, 6):
                ratio = i / HEIGHT
                color = (
                    int(11 + (26 - 11) * ratio),
                    int(16 + (30 - 16) * ratio),
                    int(32 + (62 - 32) * ratio),
                )
                pygame.draw.line(self.screen, color, (0, i), (WIDTH, i))
        for x in range(0, WIDTH, 80):
            pygame.draw.line(self.screen, (255, 255, 255, 12), (x, 0), (x, HEIGHT))
        for y in range(0, HEIGHT, 80):
            pygame.draw.line(self.screen, (255, 255, 255, 12), (0, y), (WIDTH, y))
        vignette = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        pygame.draw.rect(vignette, (0, 0, 0, 0), vignette.get_rect())
        pygame.draw.rect(vignette, (0, 0, 0, 80), vignette.get_rect(), 120)
        self.screen.blit(vignette, (0, 0))

    def draw_panel(self, rect: pygame.Rect) -> None:
        panel = pygame.Surface(rect.size, pygame.SRCALPHA)
        panel.fill(PANEL_COLOR)
        pygame.draw.rect(panel, (255, 255, 255, 25), panel.get_rect(), 2, border_radius=18)
        self.screen.blit(panel, rect)

    def draw_hands(self) -> None:
        for hand_index, history in enumerate(self.hand_paths):
            if not history:
                continue
            points = history[-1]
            for start_idx, end_idx in HAND_CONNECTIONS:
                pygame.draw.line(self.screen, CYAN, points[start_idx], points[end_idx], 8)
            for point_index, point in enumerate(points):
                radius = 10 if point_index in (4, 8, 12, 16, 20) else 6
                color = PINK if radius == 10 else WHITE
                pygame.draw.circle(self.screen, color, point, radius)

            knife_history = self.knife_paths[hand_index]
            if len(knife_history) >= 2:
                for trail_index in range(1, len(knife_history)):
                    start = knife_history[trail_index - 1]
                    end = knife_history[trail_index]
                    alpha = int(255 * (trail_index / len(knife_history)))
                    width = max(3, int(12 * (trail_index / len(knife_history))))
                    trail_surface = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
                    pygame.draw.line(trail_surface, (255, 255, 255, alpha), start, end, width)
                    pygame.draw.line(trail_surface, (0, 229, 255, alpha), start, end, max(1, width - 4))
                    self.screen.blit(trail_surface, (0, 0))

                knife_tip = knife_history[-1]
                pygame.draw.circle(self.screen, WHITE, knife_tip, 12, 2)
                pygame.draw.circle(self.screen, MINT, knife_tip, 6)

        if len(self.mouse_path) >= 2:
            pygame.draw.lines(self.screen, GOLD, False, self.mouse_path, 5)
        if self.state == "playing":
            mouse_pos = pygame.Vector2(pygame.mouse.get_pos())
            pygame.draw.circle(self.screen, (255, 255, 255), mouse_pos, 10, 2)
            pygame.draw.circle(self.screen, GOLD, mouse_pos, 18, 1)

    def draw_scoreboard(self) -> None:
        score_rect = pygame.Rect(24, 24, 260, 72)
        time_rect = pygame.Rect(WIDTH - 284, 24, 260, 72)
        self.draw_panel(score_rect)
        self.draw_panel(time_rect)
        draw_text(self.screen, f"SCORE: {self.session.score}", self.fonts.medium, CYAN, score_rect.center, center=True)
        time_color = RED if self.session.time_left <= 10 else GOLD if self.session.time_left <= 20 else WHITE
        draw_text(self.screen, f"TIME: {math.ceil(self.session.time_left)}", self.fonts.medium, time_color, time_rect.center, center=True)
        mode_text = "WEBCAM" if self.hand_tracker and self.hand_tracker.available else "MOUSE"
        mode_color = MINT if mode_text == "WEBCAM" else GOLD
        draw_chip(self.screen, mode_text, self.fonts.tiny, (15, 25, 45, 220), mode_color, pygame.Rect(WIDTH // 2 - 55, 26, 110, 34))
        slash_label = "BLADE READY" if self.session.slash_strength >= 16 else "TRACKING" if self.hand_tracker and self.hand_tracker.available else "SWIPE MOUSE"
        slash_color = PINK if self.session.slash_strength >= 16 else SOFT_BLUE if self.hand_tracker and self.hand_tracker.available else GOLD
        draw_chip(self.screen, slash_label, self.fonts.tiny, (15, 25, 45, 220), slash_color, pygame.Rect(WIDTH // 2 - 75, 66, 150, 30))

    def draw_objects(self) -> None:
        object_font = pygame.font.SysFont("verdana", 16, bold=True)
        for obj in self.game_objects:
            obj.draw(self.screen, object_font)
        for particle in self.particles:
            particle.draw(self.screen)

    def draw_tracking_status(self) -> None:
        draw_text(self.screen, self.tracker_status, self.fonts.tiny, WHITE, (24, HEIGHT - 34))
        if self.tracker_error:
            draw_text(self.screen, self.tracker_error, self.fonts.tiny, GOLD, (24, HEIGHT - 58))

    def draw_start_screen(self) -> None:
        overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        overlay.fill((7, 10, 18, 210))
        self.screen.blit(overlay, (0, 0))
        card_rect = pygame.Rect(WIDTH // 2 - 310, 95, 620, 520)
        self.draw_panel(card_rect)
        draw_chip(self.screen, "OPENCV CAMERA ARCADE", self.fonts.tiny, (0, 229, 255, 55), CYAN, pygame.Rect(WIDTH // 2 - 105, 125, 210, 34))
        draw_text(self.screen, "HAND SLICER", self.fonts.big, WHITE, (WIDTH // 2, 210), center=True)
        draw_text(self.screen, "Your hand becomes the blade. Swipe through fruit, dodge bombs.", self.fonts.small, SOFT_BLUE, (WIDTH // 2, 270), center=True)
        self.input_box.draw(self.screen)
        self.start_button.draw(self.screen)
        draw_text(self.screen, "Press Enter or Space to start", self.fonts.tiny, (210, 220, 240), (WIDTH // 2, HEIGHT // 2 + 150), center=True)
        tip_y = HEIGHT // 2 + 210
        tips = [
            ("Slice", "Swipe your hand"),
            ("Avoid", "-50 on bombs"),
            ("Survive", "60 second rush"),
        ]
        for index, (title, body) in enumerate(tips):
            tip_rect = pygame.Rect(WIDTH // 2 - 255 + index * 170, tip_y, 160, 105)
            self.draw_panel(tip_rect)
            draw_text(self.screen, title.upper(), self.fonts.tiny, MINT if index == 0 else GOLD if index == 1 else CYAN, (tip_rect.centerx, tip_rect.y + 18), center=True)
            draw_text(self.screen, body, self.fonts.tiny, WHITE, (tip_rect.centerx, tip_rect.y + 52), center=True)

    def draw_game_over_screen(self) -> None:
        overlay = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        overlay.fill((7, 10, 18, 220))
        self.screen.blit(overlay, (0, 0))
        draw_text(self.screen, "ROUND OVER", self.fonts.big, WHITE, (WIDTH // 2, 120), center=True)
        draw_text(self.screen, f"Final Score: {self.session.score}", self.fonts.medium, CYAN, (WIDTH // 2, 195), center=True)
        best_score = self.leaderboard[0]["score"] if self.leaderboard else self.session.score
        draw_text(self.screen, f"Best Score: {best_score}", self.fonts.small, GOLD, (WIDTH // 2, 235), center=True)

        board_rect = pygame.Rect(WIDTH // 2 - 220, 250, 440, 210)
        self.draw_panel(board_rect)
        draw_text(self.screen, "TOP SLICERS", self.fonts.medium, GOLD, (WIDTH // 2, 285), center=True)
        for index, entry in enumerate(self.leaderboard, start=1):
            y = 320 + (index - 1) * 28
            draw_text(self.screen, f"#{index}  {entry['name']}", self.fonts.small, WHITE, (board_rect.x + 32, y))
            draw_text(self.screen, str(entry["score"]), self.fonts.small, PINK, (board_rect.right - 70, y))

        self.restart_button.draw(self.screen)
        draw_text(self.screen, "Press Enter or Space to return to the lobby", self.fonts.tiny, SOFT_BLUE, (WIDTH // 2, 545), center=True)

    def draw_flash(self) -> None:
        if self.session.flash_ticks <= 0:
            return
        alpha = int(70 * (self.session.flash_ticks / 6))
        flash = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
        flash.fill((255, 0, 0, alpha))
        self.screen.blit(flash, (0, 0))
        self.session.flash_ticks -= 1

    def handle_events(self) -> bool:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False

            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                return False

            if self.state == "start":
                should_start = self.input_box.handle_event(event)
                keyboard_start = event.type == pygame.KEYDOWN and event.key in (pygame.K_RETURN, pygame.K_SPACE)
                if should_start or keyboard_start or self.start_button.was_clicked(event):
                    self.start_game()
            elif self.state == "game_over":
                keyboard_restart = event.type == pygame.KEYDOWN and event.key in (pygame.K_RETURN, pygame.K_SPACE)
                if keyboard_restart or self.restart_button.was_clicked(event):
                    self.reset_round()
                    self.state = "start"

        return True

    def update(self) -> None:
        if self.state == "playing":
            self.process_hand_tracking()
            self.update_mouse_path()
            self.update_timer()
            self.update_objects()
            self.detect_mouse_slices()
        else:
            self.mouse_path = []
            self.hand_paths = [[], []]
            self.knife_paths = [[], []]
            self.frame_surface = None
            self.session.slash_strength = 0.0

    def draw(self) -> None:
        self.draw_background()
        self.draw_objects()
        self.draw_hands()
        self.draw_scoreboard()
        self.draw_tracking_status()

        if self.state == "start":
            self.draw_start_screen()
        elif self.state == "game_over":
            self.draw_game_over_screen()

        self.draw_flash()
        pygame.display.flip()

    def run(self, max_frames: Optional[int] = None) -> None:
        running = True
        frames = 0
        while running:
            running = self.handle_events()
            self.update()
            self.draw()
            self.clock.tick(FPS)
            frames += 1
            if max_frames is not None and frames >= max_frames:
                running = False

        if self.hand_tracker:
            self.hand_tracker.close()
        pygame.quit()


def main() -> None:
    if "--self-test" in sys.argv:
        game = HandSlicerGame()
        game.run(max_frames=5)
        return

    game = HandSlicerGame()
    game.run()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pygame.quit()
        sys.exit(0)
