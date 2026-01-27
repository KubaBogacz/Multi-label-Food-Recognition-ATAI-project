
import os
import random

def load_ingredients(ingredient_file):
    ingredients = {}
    with open(ingredient_file, 'r') as f:
        for line in f:
            parts = line.strip().split('\t')
            if len(parts) < 2:
                 # Fallback to splitting by space if tab doesn't work, though the preview showed tab-like spacing?
                 # Actually the preview showed "0    dijon mustard". It might be tab or spaces.
                 # Let's try flexible splitting.
                 parts = line.strip().split(maxsplit=1)
            
            if len(parts) >= 2:
                try:
                    idx = int(parts[0])
                    name = parts[1]
                    ingredients[idx] = name
                except ValueError:
                    continue
    return ingredients

def inspect_dishes(class_file, ingredient_file, num_examples=10):
    ingredients_map = load_ingredients(ingredient_file)
    
    if not ingredients_map:
        print("Failed to load ingredients map.")
        return

    examples = []
    
    with open(class_file, 'r') as f:
        lines = f.readlines()
        
        # Shuffle lines to get random examples, or just take the first few.
        # Let's take a mix: first 5 and 5 random ones to cover different parts of the alphabet if sorted.
        selected_indices = list(range(min(15, len(lines))))
        if len(lines) > 5:
            remaining_indices = list(range(30, len(lines)))
            selected_indices.extend(random.sample(remaining_indices, min(5, len(remaining_indices))))
        
        selected_lines = [lines[i] for i in selected_indices]

        print(f"{'DISH NAME':<30} | INGREDIENTS")
        print("-" * 80)

        for line in selected_lines:
            parts = line.strip().split()
            if not parts:
                continue
            
            dish_name = parts[0]
            ingredient_vector = parts[1:]
            
            dish_ingredients = []
            for idx, val in enumerate(ingredient_vector):
                if val == '1':
                    dish_ingredients.append(ingredients_map.get(idx, f"Unknown({idx})"))
            
            print(f"{dish_name:<30} | {', '.join(dish_ingredients)}")

if __name__ == "__main__":
    base_dir = "data/metadata"
    class_file = os.path.join(base_dir, "class_ingredient_v2.txt")
    ingredient_file = os.path.join(base_dir, "ingredient_list_label_v2.txt")
    
    inspect_dishes(class_file, ingredient_file)
