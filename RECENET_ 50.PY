def build_resnet50_model(input_shape=(75, 75, 3), num_classes=10):
    """Build ResNet50 transfer learning model"""
    
    # Load pre-trained ResNet50
    base_model = ResNet50(
        weights='imagenet',
        include_top=False,
        input_shape=input_shape
    )
    
    # Freeze base model
    base_model.trainable = False
    
    # Build complete model
    model = models.Sequential([
        base_model,
        layers.GlobalAveragePooling2D(),
        layers.BatchNormalization(),
        layers.Dense(512, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(256, activation='relu'),
        layers.Dropout(0.3),
        layers.Dense(num_classes, activation='softmax')
    ], name='ResNet50_Transfer')
    
    return model
# Create ResNet50 model
resnet50_model = build_resnet50_model(num_classes=len(CLASSES))
resnet50_model.compile(
    optimizer=keras.optimizers.Adam(learning_rate=0.001),
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

print("\n" + "="*70)
print("RESNET50 MODEL ARCHITECTURE")
print("="*70)
resnet50_model.summary()

resnet50_history = resnet50_model.fit(
    train_datagen.flow(X_train, y_train, batch_size=BATCH_SIZE),
    validation_data=(X_val, y_val),
    epochs=EPOCHS,
    callbacks=get_callbacks('resnet50'),
    verbose=1
)