import pygame
import numpy as np
from utils import neuro

# Controls:
# Mouse - draw
# SPACE - get prediction  
# C - clear screen
# ESC - exit


WINDOW_SIZE = 400
GRID_SIZE = 28
CELL_SIZE = WINDOW_SIZE // GRID_SIZE


BLACK = (0, 0, 0)
WHITE = (255, 255, 255)


BRUSH_RADIUS = 1
BRUSH_STRENGTH = 1.0

class DigitDrawer:
    def __init__(self):
        pygame.init()
        self.screen = pygame.display.set_mode((WINDOW_SIZE, WINDOW_SIZE))
        pygame.display.set_caption("Numbers drawer")
        
        #matrix for nn, 0.0 - black, 1.0 - white
        self.grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
        
        self.drawing = False
        self.clear_screen()
    
    def clear_screen(self):
        self.screen.fill(BLACK)
        self.grid.fill(0.0)
        pygame.display.flip()
    
    def screen_to_grid(self, x, y):
        return x // CELL_SIZE, y // CELL_SIZE
    
    def draw_cell(self, grid_x, grid_y):
        if 0 <= grid_x < GRID_SIZE and 0 <= grid_y < GRID_SIZE:
            intensity = self.grid[grid_y, grid_x]
            color_value = int(intensity * 255)
            color = (color_value, color_value, color_value)
            
            rect = (grid_x * CELL_SIZE, grid_y * CELL_SIZE, CELL_SIZE, CELL_SIZE)
            pygame.draw.rect(self.screen, color, rect)
    
    def draw_with_blur(self, center_x, center_y):
        for dy in range(-BRUSH_RADIUS, BRUSH_RADIUS + 1):
            for dx in range(-BRUSH_RADIUS, BRUSH_RADIUS + 1):
                x = center_x + dx
                y = center_y + dy
                
                if 0 <= x < GRID_SIZE and 0 <= y < GRID_SIZE:
                    distance = np.sqrt(dx*dx + dy*dy)
                    
                    if distance <= BRUSH_RADIUS:
                        if distance == 0:
                            intensity = BRUSH_STRENGTH
                        else:
                            intensity = BRUSH_STRENGTH * (1 - distance / (BRUSH_RADIUS + 1))
                        
                        self.grid[y, x] = min(1.0, self.grid[y, x] + intensity * 0.3)
                        self.draw_cell(x, y)
    
    def get_prediction(self):
        flattened = self.grid.flatten().reshape(1, -1)
        prediction = neuro(flattened)
        return np.argmax(prediction)
    
    def run(self):
        clock = pygame.time.Clock()
        running = True
        
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_SPACE:
                        prediction = self.get_prediction()
                        print(f"Guess: {prediction}")
                    elif event.key == pygame.K_c:
                        self.clear_screen()
                
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1:
                        self.drawing = True
                        x, y = event.pos
                        grid_x, grid_y = self.screen_to_grid(x, y)
                        self.draw_with_blur(grid_x, grid_y)
                
                elif event.type == pygame.MOUSEBUTTONUP:
                    if event.button == 1:
                        self.drawing = False
                
                elif event.type == pygame.MOUSEMOTION:
                    if self.drawing:
                        x, y = event.pos
                        grid_x, grid_y = self.screen_to_grid(x, y)
                        self.draw_with_blur(grid_x, grid_y)
            
            pygame.display.flip()
            clock.tick(120)
        
        pygame.quit()

if __name__ == "__main__":
    drawer = DigitDrawer()
    drawer.run()