"""
Script used to convert class_ingredient.txt from old ingredient labels to v2 ingredient labels.
This maps the 399-dimensional ingredient vectors to 319-dimensional vectors based on v2.
"""

# Read ingredient mappings
old_ingredients = {}  # old_id -> ingredient_name
new_ingredients = {}  # ingredient_name -> new_id

# Read old ingredient list (399 ingredients)
with open('data/metadata/ingredient_list_label.txt', 'r') as f:
    for line in f:
        parts = line.strip().split(',', 1)
        if len(parts) == 2:
            old_id = int(parts[0])
            ingredient_name = parts[1]
            old_ingredients[old_id] = ingredient_name

# Read new ingredient list (319 ingredients)
with open('data/metadata/ingredient_list_label_v2.txt', 'r') as f:
    for line in f:
        parts = line.strip().split('\t', 1)
        if len(parts) == 2:
            new_id = int(parts[0])
            ingredient_name = parts[1]
            new_ingredients[ingredient_name] = new_id

print(f"Old ingredients: {len(old_ingredients)}")
print(f"New ingredients: {len(new_ingredients)}")

# Find max new ID to determine vector size
max_new_id = max(new_ingredients.values())
vector_size = max_new_id + 1
print(f"Vector size needed: {vector_size}")

# Create mapping from old index to new index (or None if not in v2)
old_to_new = {}
for old_id, ingredient_name in old_ingredients.items():
    if ingredient_name in new_ingredients:
        old_to_new[old_id] = new_ingredients[ingredient_name]
    else:
        old_to_new[old_id] = None

# Count how many ingredients were preserved
preserved = sum(1 for v in old_to_new.values() if v is not None)
print(f"Ingredients preserved in v2: {preserved}/{len(old_ingredients)}")

# Read class_ingredient.txt and convert to v2
with open('data/metadata/class_ingredient.txt', 'r') as f:
    lines = f.readlines()

output_lines = []
for line in lines:
    parts = line.strip().split()
    if len(parts) < 2:
        continue
    
    class_name = parts[0]
    old_vector = [int(x) for x in parts[1:]]
    
    if len(old_vector) != len(old_ingredients):
        print(f"Warning: {class_name} has {len(old_vector)} values, expected {len(old_ingredients)}")
        continue
    
    # Create new vector with proper size
    new_vector = [0] * vector_size
    
    # Map old ingredients to new positions
    for old_id, value in enumerate(old_vector):
        if value == 1:  # This ingredient is present in the dish
            new_id = old_to_new.get(old_id)
            if new_id is not None:  # Ingredient exists in v2
                new_vector[new_id] = 1
    
    # Format output
    vector_str = ' '.join(map(str, new_vector))
    output_lines.append(f"{class_name} {vector_str}\n")

# Write to new file
with open('data/metadata/class_ingredient_v2.txt', 'w') as f:
    f.writelines(output_lines)

print(f"\nCreated class_ingredient_v2.txt with {len(output_lines)} classes")
print(f"Vector dimension: {vector_size}")
